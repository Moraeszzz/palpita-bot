"""
AUTO-TRADE no processo do dashboard: envia ordens BUY reais via trading_engine,
filtrando por tipo (bitcoin / rodovia / rua) e % por tipo.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import database as db
import trading_engine as te
from api_client import PrevisaoClient
from security import encrypt
from utils.validators import validate_api_key, validate_secret_key

logger = logging.getLogger(__name__)

INTERVAL_SEC = int(os.environ.get("AUTO_TRADE_INTERVAL_SEC", os.environ.get("SCAN_INTERVAL_SEC", "5")))

_lock = asyncio.Lock()
_state: dict[str, Any] = {
    "ativo": False,
    "toggle_bitcoin": True,
    "toggle_rodovia": True,
    "toggle_rua": True,
    "pct_bitcoin": 2.5,
    "pct_rodovia": 2.5,
    "pct_rua": 2.5,
    "ultima_execucao": None,
    "ultimo_ops": [],
    "ultimo_erro": None,
    "ticks": 0,
}
_worker: Optional[asyncio.Task] = None


def is_active() -> bool:
    return bool(_state.get("ativo"))


def _tipos_habilitados() -> list[str]:
    t = []
    if _state.get("toggle_bitcoin"):
        t.append("bitcoin")
    if _state.get("toggle_rodovia"):
        t.append("rodovia")
    if _state.get("toggle_rua"):
        t.append("rua")
    return t


def _cfg_extra() -> dict:
    return {
        "tipos_habilitados": _tipos_habilitados(),
        "pct_por_tipo": {
            "bitcoin": float(_state.get("pct_bitcoin", 2.5)),
            "rodovia": float(_state.get("pct_rodovia", 2.5)),
            "rua": float(_state.get("pct_rua", 2.5)),
        },
    }


def _clamp_pct(v: float) -> float:
    return max(0.1, min(float(v), 10.0))


async def _ensure_user_row() -> dict:
    await db.upsert_usuario(db.DASHBOARD_AUTOTRADE_TELEGRAM_ID, "autotrade_dashboard")
    u = await db.get_usuario(db.DASHBOARD_AUTOTRADE_TELEGRAM_ID)
    if not u:
        raise RuntimeError("Falha ao criar usuário AUTO-TRADE")
    return u


async def _loop() -> None:
    stats = {"count": 0}
    while _state["ativo"]:
        _state["ultimo_erro"] = None
        _state["ultimo_ops"] = []
        try:
            u = await _ensure_user_row()
            if not u.get("api_key_enc"):
                _state["ultimo_erro"] = "Chaves API não configuradas"
                await asyncio.sleep(INTERVAL_SEC)
                continue
            if not _tipos_habilitados():
                _state["ultimo_erro"] = "Ative ao menos um evento (BTC / Rodovia / Rua)"
                await asyncio.sleep(INTERVAL_SEC)
                continue
            ops = await te.run_ciclo_usuario(u, stats, cfg_extra=_cfg_extra())
            _state["ultimo_ops"] = ops or []
            if ops:
                logger.info("AUTO-TRADE: %s ordem(ns) neste tick", len(ops))
            await te.verificar_posicoes_abertas(u)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("AUTO-TRADE tick")
            _state["ultimo_erro"] = str(e)
        _state["ticks"] = int(_state.get("ticks", 0)) + 1
        _state["ultima_execucao"] = datetime.now(timezone.utc).isoformat()
        await asyncio.sleep(INTERVAL_SEC)


async def iniciar(
    api_key: str,
    secret_key: str,
    *,
    bitcoin: bool = True,
    rodovia: bool = True,
    rua: bool = True,
    pct_bitcoin: float = 2.5,
    pct_rodovia: float = 2.5,
    pct_rua: float = 2.5,
) -> dict:
    global _worker
    import live_simulation as live_sim

    if live_sim.is_monitoring_active():
        return {
            "ok": False,
            "mensagem": "Pare o monitoramento ao vivo (simulação) antes de ativar o AUTO-TRADE.",
        }

    ak, sk = (api_key or "").strip(), (secret_key or "").strip()
    ok, msg = validate_api_key(ak)
    if not ok:
        return {"ok": False, "mensagem": msg}
    ok2, msg2 = validate_secret_key(sk)
    if not ok2:
        return {"ok": False, "mensagem": msg2}

    probe = PrevisaoClient(ak, sk)
    try:
        bals = await probe.get_balance()
        if bals is None:
            return {
                "ok": False,
                "mensagem": "A API não autenticou suas chaves. Confira pk_ e sk_ no painel Previsao.io.",
            }
    finally:
        await probe.close()

    toggles_on = [bitcoin, rodovia, rua]
    if not any(toggles_on):
        return {"ok": False, "mensagem": "Ative ao menos um evento (BTC / Rodovia / Rua)."}

    await db.upsert_usuario(db.DASHBOARD_AUTOTRADE_TELEGRAM_ID, "autotrade_dashboard")
    await db.salvar_credenciais(
        db.DASHBOARD_AUTOTRADE_TELEGRAM_ID,
        encrypt(ak),
        encrypt(sk),
    )

    async with _lock:
        if _state["ativo"]:
            return {"ok": False, "mensagem": "AUTO-TRADE já está ativo."}
        _state["toggle_bitcoin"] = bool(bitcoin)
        _state["toggle_rodovia"] = bool(rodovia)
        _state["toggle_rua"] = bool(rua)
        _state["pct_bitcoin"] = _clamp_pct(pct_bitcoin)
        _state["pct_rodovia"] = _clamp_pct(pct_rodovia)
        _state["pct_rua"] = _clamp_pct(pct_rua)
        _state["ticks"] = 0
        _state["ultimo_erro"] = None
        _state["ultimo_ops"] = []
        _state["ativo"] = True
        _worker = asyncio.get_running_loop().create_task(_loop())

    return {
        "ok": True,
        "mensagem": "AUTO-TRADE iniciado: ordens reais serão enviadas conforme o modelo e a janela de apostas.",
        "intervalo_s": INTERVAL_SEC,
    }


async def parar() -> dict:
    global _worker
    async with _lock:
        _state["ativo"] = False
        t = _worker
        _worker = None
    if t:
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass
    await db.limpar_credenciais_usuario(db.DASHBOARD_AUTOTRADE_TELEGRAM_ID)
    return {"ok": True, "mensagem": "AUTO-TRADE parado; chaves do painel foram removidas do banco local."}


async def atualizar_opcoes(
    *,
    bitcoin: Optional[bool] = None,
    rodovia: Optional[bool] = None,
    rua: Optional[bool] = None,
    pct_bitcoin: Optional[float] = None,
    pct_rodovia: Optional[float] = None,
    pct_rua: Optional[float] = None,
) -> dict:
    async with _lock:
        if not _state["ativo"]:
            return {"ok": False, "mensagem": "AUTO-TRADE não está ativo."}
        if bitcoin is not None:
            _state["toggle_bitcoin"] = bool(bitcoin)
        if rodovia is not None:
            _state["toggle_rodovia"] = bool(rodovia)
        if rua is not None:
            _state["toggle_rua"] = bool(rua)
        if pct_bitcoin is not None:
            _state["pct_bitcoin"] = _clamp_pct(pct_bitcoin)
        if pct_rodovia is not None:
            _state["pct_rodovia"] = _clamp_pct(pct_rodovia)
        if pct_rua is not None:
            _state["pct_rua"] = _clamp_pct(pct_rua)
        if not _tipos_habilitados():
            return {"ok": False, "mensagem": "Mantenha ao menos um evento ativo."}
    return {"ok": True}


def estado_snapshot() -> dict:
    return {
        "ativo": _state["ativo"],
        "toggle_bitcoin": _state["toggle_bitcoin"],
        "toggle_rodovia": _state["toggle_rodovia"],
        "toggle_rua": _state["toggle_rua"],
        "pct_bitcoin": _state["pct_bitcoin"],
        "pct_rodovia": _state["pct_rodovia"],
        "pct_rua": _state["pct_rua"],
        "ticks": _state["ticks"],
        "ultima_execucao": _state["ultima_execucao"],
        "ultimo_erro": _state["ultimo_erro"],
        "ultimo_ops": list(_state.get("ultimo_ops") or []),
        "intervalo_s": INTERVAL_SEC,
        "tipos_habilitados": _tipos_habilitados(),
    }
