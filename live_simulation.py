"""
Simulação ao vivo no dashboard: exige API Key + Secret Key do usuário para autenticar
na Previsao.io (ler saldo/conta) enquanto consome mercado e livro; não envia ordens.
Banca virtual + feed de análise + posições em papel.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

import database as db
import learning_engine as le
import strategies
from api_client import PrevisaoClient, preco_mid_lado_unico
from market_allowlist import get_allowed_market_ids, get_blocked_market_ids
from market_round import pode_apostar_nesta_rodada, round_opens_key
from trading_engine import inferir_tipo_mercado
from utils.event_local import chave_local_evento
from utils.validators import validate_api_key, validate_secret_key

logger = logging.getLogger(__name__)

TICK_INTERVAL_SEC = int(os.environ.get("LIVE_SIM_INTERVAL_SEC", "5"))


def _skip_db_inserts() -> bool:
    """Evita duplicar historico_eventos quando o coletor público já grava no mesmo processo."""
    return os.environ.get("LIVE_SIM_SKIP_DB_INSERTS", "").lower() in ("1", "true", "yes")
MAX_FEED = 120
MAX_CLOSED = 80
MAX_OPEN_POSITIONS = 25
_lock = asyncio.Lock()
_state: dict[str, Any] = {
    "ativo": False,
    "banca": 1000.0,
    "banca_inicial": 1000.0,
    "tipos": ["rodovia", "rua", "bitcoin"],
    "pct_map": {"rodovia": 2.0, "rua": 2.0, "bitcoin": 2.0},
    "feed": deque(maxlen=MAX_FEED),
    "posicoes_abertas": [],
    "ultimas_operacoes": deque(maxlen=MAX_CLOSED),
    "ticks": 0,
    "ultima_atualizacao": None,
    "erro": None,
    "avisos": "",
    "rodadas_apostadas": set(),  # f"{market_id}:{opensAt}" — uma aposta em papel por rodada
    "api_key": "",
    "api_secret": "",
    "ultimo_saldo_brl": None,
}

_worker_task: Optional[asyncio.Task] = None


def is_monitoring_active() -> bool:
    return bool(_state.get("ativo"))


def _valor_operacao(banca: float, tipo: str) -> float:
    pct = min(_state["pct_map"].get(tipo, 2.0), 10.0) / 100.0
    v = banca * pct
    v = min(v, banca * 0.10)
    return min(v, banca * 0.99) if banca > 0 else 0.0


def _lucro_pct(decisao: str, entrada: float, saida: float) -> float:
    e = entrada + 1e-12
    if decisao == "BUY":
        return (saida - entrada) / e
    return (entrada - saida) / e


async def _fechar_posicao(p: dict, preco_saida: float, motivo: str) -> None:
    lp = _lucro_pct(p["decisao"], p["preco_entrada"], preco_saida)
    lucro_brl = p["valor_op"] * lp
    resultado = "WIN" if lucro_brl > 0 else ("EVEN" if lucro_brl == 0 else "LOSS")
    _state["banca"] = max(0.01, round(_state["banca"] + lucro_brl, 4))
    op = {
        "tipo": p["tipo"],
        "decisao": p["decisao"],
        "score_entrada": p["score"],
        "preco_entrada": round(p["preco_entrada"], 4),
        "preco_saida": round(preco_saida, 4),
        "valor_op": round(p["valor_op"], 4),
        "lucro": round(lucro_brl, 4),
        "resultado": resultado,
        "motivo_fechamento": motivo,
        "mercado": p.get("titulo", ""),
        "fechado_em": datetime.now(timezone.utc).isoformat(),
    }
    _state["ultimas_operacoes"].appendleft(op)
    _state["posicoes_abertas"] = [
        x for x in _state["posicoes_abertas"] if x["selection_id"] != p["selection_id"]
    ]


async def _tick(client: PrevisaoClient) -> None:
    pesos = await db.get_pesos()
    agora = datetime.now(timezone.utc)

    try:
        bals = await client.get_balance()
        if bals is not None:
            for b in bals:
                if b.get("currency") == "BRL":
                    _state["ultimo_saldo_brl"] = round(
                        float(b.get("amount", 0)) - float(b.get("locked", 0)), 4
                    )
                    break
    except Exception:
        pass

    allowed = get_allowed_market_ids()
    blocked = get_blocked_market_ids()
    if not allowed:
        _state["erro"] = "ALLOWED_MARKET_IDS vazio: configure os IDs dos mercados em .env"
        return

    _state["erro"] = None
    _state["ticks"] += 1

    for market_id in sorted(allowed):
        if market_id in blocked:
            continue
        market = await client.get_market(market_id)
        if not market:
            continue

        tem_pos_aqui = any(p["market_id"] == market_id for p in _state["posicoes_abertas"])
        if tem_pos_aqui:
            market = await client.get_market(market_id) or market

        status_m_base = market.get("status", "OPEN")
        if status_m_base == "RESOLVED":
            if tem_pos_aqui:
                ps = await client.get_mid_price(market_id) or 0.5
                for p in list(_state["posicoes_abertas"]):
                    if p["market_id"] == market_id:
                        await _fechar_posicao(p, ps, "mercado_resolvido")
            continue

        if status_m_base != "OPEN":
            continue

        title = market.get("title", "")
        slug = market.get("slug", "")
        tipo = inferir_tipo_mercado(title, slug, [], market_id=market_id)
        if tipo not in _state["tipos"]:
            continue

        ob = await client.get_orderbook(market_id=market_id, limit=8)
        if not ob or not ob.get("selections"):
            continue

        sel_labels = {
            int(s["id"]): (s.get("label") or s.get("name") or "")
            for s in (market.get("selections") or [])
            if s.get("id") is not None
        }

        dia_sem = agora.weekday()
        hora = agora.hour
        minuto = agora.minute

        round_key = round_opens_key(market)
        dentro_apostas = pode_apostar_nesta_rodada(market, agora)
        chave_rodada = f"{market_id}:{round_key}" if round_key else ""

        ja_posicionado = tem_pos_aqui
        candidatos: list[dict] = []

        for sel in ob["selections"]:
            sel_id = sel["selectionId"]
            mid, bb_m, ba_m = preco_mid_lado_unico(sel)
            if mid is None:
                continue

            nome_sel = sel.get("name") or sel_labels.get(sel_id) or str(sel_id)
            local = chave_local_evento(tipo, market, slug, nome_sel)
            if not _skip_db_inserts():
                await db.inserir_evento(
                    tipo_evento=tipo,
                    market_id=market_id,
                    selection_id=sel_id,
                    local=local,
                    valor=float(mid),
                    metadata={
                        "titulo": title,
                        "bid": bb_m,
                        "ask": ba_m,
                        "live_sim": True,
                    },
                )
                await le.atualizar_features_grupo(tipo, local, dia_sem, hora, minuto)

            # Preço para análise e feed: sempre o mid (um lado do livro basta).
            preco_tick = float(mid)
            evs = await db.buscar_eventos_recentes_por_local(tipo, local, limite=40)
            historico_rec = [float(e["valor"]) for e in reversed(evs)]

            score, det, decisao = await strategies.analisar(
                tipo_evento=tipo,
                local=local,
                market_id=market_id,
                selection_id=sel_id,
                preco_atual=preco_tick,
                historico_recente=historico_rec,
                pesos=pesos,
            )

            merit = float(score)
            bids = sel.get("bids", [])
            asks = sel.get("asks", [])
            livro_completo = bool(bids and asks)
            _state["feed"].appendleft(
                {
                    "ts": agora.isoformat(),
                    "mercado": title[:80],
                    "slug": slug,
                    "tipo": tipo,
                    "selection_id": sel_id,
                    "market_id": market_id,
                    "preco": round(preco_tick, 4),
                    "score": round(score, 2),
                    "merito": round(merit, 2),
                    "decisao": decisao,
                    "status_mercado": status_m_base,
                    "round_opens_at": round_key,
                    "janela_apostas": dentro_apostas,
                    "livro_completo": livro_completo,
                }
            )

            # Papel / preço de entrada: exige bid+ask (preço executável).
            if not livro_completo:
                continue

            best_bid = float(bids[0]["price"])
            best_ask = float(asks[0]["price"])
            preco_atual = (best_bid + best_ask) / 2

            candidatos.append(
                {
                    "merit": merit,
                    "score": score,
                    "det": det,
                    "sel_id": sel_id,
                    "preco_atual": preco_atual,
                }
            )

        ja_apostou_rodada = bool(chave_rodada and chave_rodada in _state["rodadas_apostadas"])
        if (
            not ja_posicionado
            and not ja_apostou_rodada
            and dentro_apostas
            and candidatos
            and len(_state["posicoes_abertas"]) < MAX_OPEN_POSITIONS
        ):
            best = max(candidatos, key=lambda c: c["merit"])
            valor_op = _valor_operacao(_state["banca"], tipo)
            if valor_op > 0 and _state["banca"] > 0:
                _state["posicoes_abertas"].append(
                    {
                        "selection_id": best["sel_id"],
                        "market_id": market_id,
                        "tipo": tipo,
                        "decisao": "BUY",
                        "preco_entrada": best["preco_atual"],
                        "valor_op": valor_op,
                        "score": round(best["score"], 2),
                        "titulo": title[:100],
                        "aberto_em": agora.isoformat(),
                        "estrategia": best["det"].get("estrategia", tipo),
                        "round_opens_at": round_key,
                    }
                )
                if chave_rodada:
                    _state["rodadas_apostadas"].add(chave_rodada)


async def _loop() -> None:
    api_key = (_state.get("api_key") or "").strip()
    secret = (_state.get("api_secret") or "").strip()
    if not api_key or not secret:
        _state["erro"] = "Chaves da API ausentes; pare e inicie novamente com pk_ e sk_."
        _state["ativo"] = False
        return

    client = PrevisaoClient(api_key, secret)
    try:
        while _state["ativo"]:
            try:
                await _tick(client)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.exception("live_sim tick")
                _state["erro"] = str(e)
            _state["ultima_atualizacao"] = datetime.now(timezone.utc).isoformat()
            await asyncio.sleep(TICK_INTERVAL_SEC)
    finally:
        await client.close()


async def iniciar(
    banca: float,
    pct_rodovia: float,
    pct_rua: float,
    pct_bitcoin: float,
    tipos: list[str],
    api_key: str,
    secret_key: str,
) -> dict:
    global _worker_task
    api_key = (api_key or "").strip()
    secret_key = (secret_key or "").strip()
    ok, msg = validate_api_key(api_key)
    if not ok:
        return {"ok": False, "mensagem": msg}
    ok2, msg2 = validate_secret_key(secret_key)
    if not ok2:
        return {"ok": False, "mensagem": msg2}

    import auto_trade_service as ats

    if ats.is_active():
        return {
            "ok": False,
            "mensagem": "Pare o AUTO-TRADE antes de iniciar o monitoramento ao vivo (simulação).",
        }

    await parar()

    probe = PrevisaoClient(api_key, secret_key)
    try:
        bals = await probe.get_balance()
        if bals is None:
            return {
                "ok": False,
                "mensagem": "A API não autenticou suas chaves. Confira pk_ e sk_ no painel Previsao.io.",
            }
    finally:
        await probe.close()

    async with _lock:
        pct_map = {
            "rodovia": min(pct_rodovia, 10.0),
            "rua": min(pct_rua, 10.0),
            "bitcoin": min(pct_bitcoin, 10.0),
        }
        tipos = [t for t in tipos if t in ("rodovia", "rua", "bitcoin")]
        if not tipos:
            return {"ok": False, "mensagem": "Selecione ao menos um tipo de evento."}

        _state["api_key"] = api_key
        _state["api_secret"] = secret_key
        _state["ultimo_saldo_brl"] = None
        _state["ativo"] = True
        _state["banca"] = banca
        _state["banca_inicial"] = banca
        _state["tipos"] = tipos
        _state["pct_map"] = pct_map
        _state["feed"].clear()
        _state["posicoes_abertas"] = []
        _state["rodadas_apostadas"].clear()
        _state["ultimas_operacoes"].clear()
        _state["ticks"] = 0
        _state["erro"] = None
        _state["avisos"] = (
            "Autenticado com suas chaves: leitura de saldo BRL e dados da conta; "
            "mercado/livro em tempo real. Nenhuma ordem real é enviada (só simulação em papel)."
        )

        _worker_task = asyncio.get_running_loop().create_task(_loop())
        return {"ok": True, "mensagem": "Monitoramento iniciado.", "intervalo_s": TICK_INTERVAL_SEC}


async def parar() -> dict:
    global _worker_task
    async with _lock:
        _state["ativo"] = False
        _state["api_key"] = ""
        _state["api_secret"] = ""
        t = _worker_task
        _worker_task = None
    if t:
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass
    return {"ok": True, "mensagem": "Monitoramento parado."}


def estado_snapshot() -> dict:
    feed = list(_state["feed"])[:80]
    ops = list(_state["ultimas_operacoes"])[:40]
    return {
        "ativo": _state["ativo"],
        "banca": round(_state["banca"], 4),
        "banca_inicial": round(_state["banca_inicial"], 4),
        "tipos": list(_state["tipos"]),
        "pct_map": dict(_state["pct_map"]),
        "ticks": _state["ticks"],
        "ultima_atualizacao": _state["ultima_atualizacao"],
        "erro": _state["erro"],
        "avisos": _state["avisos"],
        "intervalo_s": TICK_INTERVAL_SEC,
        "feed": feed,
        "posicoes_abertas": list(_state["posicoes_abertas"]),
        "ultimas_operacoes": ops,
        "hard_cap_10pct": True,
        "ultimo_saldo_brl": _state.get("ultimo_saldo_brl"),
    }
