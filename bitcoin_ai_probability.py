"""
Probabilidade Bitcoin (Sobe vs Desce) a partir do histórico SQLite.

Modelo reduzido: frequência histórica ponderada no tempo (Laplace) e ajuste por
erros recentes no hub (dropout). Indicadores de médias móveis, tendência e
padrão horário foram removidos.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import aiohttp

import database as db
from api_client import REQUEST_TIMEOUT
from hub_dropout import avaliar_dropout_hub, encolher_probabilidade_dropout
from palpita_public import get_market, list_open_markets_all_pages, pick_latest_market_id_per_tipo
from palpita_resultados_watcher import _classificar_mais_ate

logger = logging.getLogger(__name__)

CACHE_TTL_SEC = 90.0


def _env_truthy(*keys: str, default: str = "1") -> bool:
    raw = ""
    for k in keys:
        v = (os.environ.get(k) or "").strip()
        if v:
            raw = v
            break
    if not raw:
        raw = default
    return raw.lower() not in {"0", "false", "no", "off"}


def _env_float_first(default: str, *keys: str) -> float:
    for k in keys:
        s = (os.environ.get(k) or "").strip()
        if s:
            return max(0.0, min(0.25, float(s)))
    return max(0.0, min(0.25, float(default)))


BITCOIN_INVERTER_SINAL = _env_truthy("BITCOIN_INVERTER_SINAL", "INVERT_BTC", default="0")
BITCOIN_NEUTRAL_MARGIN = _env_float_first("0.015", "BITCOIN_NEUTRAL_MARGIN", "MARGIN_BTC")
_cache_payload: Optional[dict[str, Any]] = None
_cache_market_id: Optional[int] = None
_cache_ts: float = 0.0


def _lado_sobe_desce_resultado(row: dict[str, Any]) -> Optional[str]:
    rs = row.get("resultado_selection_id")
    if rs is None:
        return None
    try:
        rs_i = int(rs)
    except (TypeError, ValueError):
        return None
    md_id = row.get("opcao_mais_de_id")
    at_id = row.get("opcao_ate_id")
    try:
        if md_id is not None and int(md_id) == rs_i:
            return "sobe"
    except (TypeError, ValueError):
        pass
    try:
        if at_id is not None and int(at_id) == rs_i:
            return "desce"
    except (TypeError, ValueError):
        pass
    lbl = str(row.get("resultado_label") or "").lower()
    if "sobe" in lbl:
        return "sobe"
    if "desce" in lbl:
        return "desce"
    return None


def _probabilidade_sobe_ponderada(rows: list[dict[str, Any]], alpha: float = 1.0) -> float:
    wm = wa = 0.0
    tw = 0.0
    for i, r in enumerate(rows):
        lado = _lado_sobe_desce_resultado(r)
        if lado not in ("sobe", "desce"):
            continue
        w = 1.0 / (1.0 + i * 0.14)
        tw += w
        if lado == "sobe":
            wm += w
        else:
            wa += w
    if tw <= 0:
        return 0.5
    return (wm + alpha) / (tw + 2.0 * alpha)


def _to_pct(v: float) -> float:
    return max(0.05, min(0.95, float(v)))


async def obter_mercado_bitcoin_aberto() -> tuple[
    Optional[int],
    Optional[str],
    Optional[int],
    Optional[int],
    Optional[str],
    Optional[str],
]:
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            items = await list_open_markets_all_pages(session)
            ids = pick_latest_market_id_per_tipo(items)
            mid = ids.get("bitcoin")
            if not mid:
                return None, None, None, None, None, None
            m = await get_market(session, int(mid))
            if not m:
                return None, None, None, None, None, None
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
            ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
            slug = (m.get("slug") or "") or ""
            lab_s = (ml or "Sobe").strip()
            lab_d = (al or "Desce").strip()
            return int(mid), slug, mid_mais, mid_ate, lab_s, lab_d
    except Exception:
        logger.exception("obter_mercado_bitcoin_aberto")
        return None, None, None, None, None, None


def obter_cache_probabilidade_bitcoin(market_id: int) -> Optional[dict[str, Any]]:
    global _cache_payload, _cache_market_id, _cache_ts
    if _cache_payload is None or _cache_market_id != market_id:
        return None
    if (time.time() - _cache_ts) >= CACHE_TTL_SEC:
        return None
    return dict(_cache_payload)


def definir_cache_probabilidade_bitcoin(payload: dict[str, Any], market_id: int) -> None:
    global _cache_payload, _cache_market_id, _cache_ts
    _cache_payload = dict(payload)
    _cache_market_id = market_id
    _cache_ts = time.time()


def limpar_cache_probabilidade_bitcoin() -> None:
    global _cache_payload, _cache_market_id, _cache_ts
    _cache_payload = None
    _cache_market_id = None
    _cache_ts = 0.0


async def disparar_analise_automatica_bitcoin(market_id: int, limite_historico: int = 120) -> None:
    mid = int(market_id)
    if await db.obter_payload_analise_bitcoin_json(mid):
        return
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            m = await get_market(session, mid)
            if not m:
                return
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
        ml, al, sid_s, sid_d = _classificar_mais_ate(sels)
        if sid_s is None or sid_d is None:
            return
        await analisar_probabilidade_bitcoin(
            rotulo_sobe=(ml or "Sobe").strip(),
            rotulo_desce=(al or "Desce").strip(),
            limite_historico=limite_historico,
            market_id_cache=mid,
            opcao_sobe_id=int(sid_s),
            opcao_desce_id=int(sid_d),
        )
    except Exception:
        logger.exception("disparar_analise_automatica_bitcoin mid=%s", market_id)


async def analisar_probabilidade_bitcoin(
    *,
    rotulo_sobe: str,
    rotulo_desce: str,
    limite_historico: int = 120,
    market_id_cache: Optional[int] = None,
    opcao_sobe_id: Optional[int] = None,
    opcao_desce_id: Optional[int] = None,
) -> dict[str, Any]:
    if market_id_cache is not None:
        frozen = await db.obter_payload_analise_bitcoin_json(int(market_id_cache))
        if frozen is not None:
            return dict(frozen)

    lim = max(15, min(int(limite_historico), 500))
    rows = await db.listar_palpita_resultados(tipo_evento="bitcoin", limite=lim)

    base = _probabilidade_sobe_ponderada(rows, alpha=1.0)
    hub_rows = await db.listar_ultimos_acertos_analise_bitcoin_detalhe(50)
    drop_hub = avaliar_dropout_hub(hub_rows)
    base = encolher_probabilidade_dropout(base, drop_hub)

    ps_modelo = _to_pct(base)
    pd_modelo = _to_pct(1.0 - ps_modelo)

    if BITCOIN_INVERTER_SINAL:
        ps = pd_modelo
        pd = ps_modelo
    else:
        ps = ps_modelo
        pd = pd_modelo

    ent_lado = "sobe" if ps >= pd else "desce"
    ent_pct = round((ps if ent_lado == "sobe" else pd) * 100.0, 1)
    ent_rot = rotulo_sobe if ent_lado == "sobe" else rotulo_desce
    zona_neutra = BITCOIN_NEUTRAL_MARGIN > 0 and abs(float(ps) - 0.5) <= BITCOIN_NEUTRAL_MARGIN

    resumo = (
        f"Modelo reduzido: frequência histórica ponderada (sem médias móveis nem padrão horário). "
        f"P(Sobe) base ≈ {round(base, 4)} após dropout do hub."
    )

    out: dict[str, Any] = {
        "fonte": "bitcoin_historico_ponderado",
        "probabilidade_sobe": round(ps, 4),
        "probabilidade_desce": round(pd, 4),
        "probabilidade_mais_de": round(ps, 4),
        "probabilidade_ate": round(pd, 4),
        "proximo_mercado": {"sobe": rotulo_sobe, "desce": rotulo_desce},
        "fatores_temporais": {
            "inversao_sinal_ativa": bool(BITCOIN_INVERTER_SINAL),
            "dropout_erro_hub": drop_hub,
            "margem_neutralidade": round(BITCOIN_NEUTRAL_MARGIN, 5),
            "zona_neutra": zona_neutra,
        },
        "entrada": {
            "lado": ent_lado,
            "rotulo": ent_rot,
            "percentual": ent_pct,
            "zona_neutra": zona_neutra,
        },
        "resumo_pt": resumo,
        "n_linhas_historico": len(rows),
    }

    if market_id_cache is not None and opcao_sobe_id is not None and opcao_desce_id is not None:
        await db.tentar_persistir_analise_bitcoin_inicial(
            int(market_id_cache),
            out,
            int(opcao_sobe_id),
            int(opcao_desce_id),
        )
        definir_cache_probabilidade_bitcoin(out, int(market_id_cache))
    return out
