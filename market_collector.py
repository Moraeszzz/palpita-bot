"""
Coleta contínua de mercados abertos (API pública Previsao.io): grava histórico de preços
e atualiza features agregadas para leituras posteriores mais ricas — sem ordens, sem banca virtual.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import database as db
import learning_engine as le
from api_client import PrevisaoClient, preco_mid_lado_unico
from event_catalog import meta_tipo_evento
from market_allowlist import get_allowed_market_ids, get_blocked_market_ids
from market_round import pode_apostar_nesta_rodada, round_opens_key, utc_now
from trading_engine import compute_market_best_leg, inferir_tipo_mercado
from utils.event_local import chave_local_evento
from utils.market_resolution import label_for_selection, winning_selection_id_from_market

logger = logging.getLogger(__name__)

COLLECTOR_INTERVAL_SEC = int(os.environ.get("COLLECTOR_INTERVAL_SEC", "5"))
TIPOS_COLETADOS = frozenset({"rodovia", "rua", "bitcoin"})

_client: Optional[PrevisaoClient] = None
_client_lock = asyncio.Lock()
_stats: dict[str, Any] = {
    "ticks": 0,
    "ultima_execucao": None,
    "ultimo_inserted": 0,
    "ultimo_erro": None,
}

# Última chave de rodada (opensAt) por mercado — detecta troca de rodada sem RESOLVED na API.
_last_round_key: dict[int, Optional[str]] = {}


async def _get_client() -> PrevisaoClient:
    global _client
    async with _client_lock:
        if _client is None:
            _client = PrevisaoClient("market-collector", "market-collector")
        return _client


async def shutdown_collector() -> None:
    global _client
    async with _client_lock:
        if _client is not None:
            await _client.close()
            _client = None


async def run_collection_tick() -> dict:
    """
    Uma passada: mercados OPEN → orderbook → historico_eventos + features;
    mercados RESOLVED → fecha registro de rodada (esperado vs resultado);
    na janela de apostas grava/atualiza abertura do modelo (independente de simulação).
    """
    global _stats, _last_round_key

    agora = datetime.now(timezone.utc)
    dia_sem, hora, minuto = agora.weekday(), agora.hour, agora.minute
    inserted = 0
    mercados_ok = 0

    try:
        client = await _get_client()
        allowed = get_allowed_market_ids()
        blocked = get_blocked_market_ids()
        if not allowed:
            _stats["ultimo_erro"] = "ALLOWED_MARKET_IDS vazio (defina IDs em .env)"
            return {"ok": False, "inserted": 0, "mercados": 0, "erro": _stats["ultimo_erro"]}

        _stats["ultimo_erro"] = None
        pesos = await db.get_pesos()

        for market_id in sorted(allowed):
            if market_id in blocked:
                continue
            market = await client.get_market(market_id)
            if not market:
                continue

            title = market.get("title", "")
            slug = market.get("slug", "")
            tipo = inferir_tipo_mercado(title, slug, [], market_id=market_id)
            if tipo not in TIPOS_COLETADOS:
                continue

            st = market.get("status", "")

            if st == "RESOLVED":
                rk_res = round_opens_key(market)
                wid = winning_selection_id_from_market(market)
                wlbl = label_for_selection(market, wid) if wid is not None else None
                meta = meta_tipo_evento(tipo)
                await db.fechar_registro_rodada_resolucao(
                    market_id,
                    rk_res,
                    tipo,
                    meta["pergunta"],
                    meta["duracao"],
                    str(title or ""),
                    str(slug or ""),
                    wid,
                    wlbl,
                )
                _last_round_key.pop(market_id, None)
                continue

            if st != "OPEN":
                continue

            rk = round_opens_key(market)
            prev = _last_round_key.get(market_id)
            if prev and rk and prev != rk:
                await db.marcar_registro_rodada_superada(market_id, prev)
            if rk:
                _last_round_key[market_id] = rk

            ob = await client.get_orderbook(market_id=market_id, limit=10)
            if not ob or not ob.get("selections"):
                continue

            sel_labels = {
                int(s["id"]): (s.get("label") or s.get("name") or "")
                for s in (market.get("selections") or [])
                if s.get("id") is not None
            }

            tem_inserts = False
            for sel in ob["selections"]:
                sel_id = sel["selectionId"]
                mid, bb_m, ba_m = preco_mid_lado_unico(sel)
                if mid is None:
                    continue
                nome_sel = sel.get("name") or sel_labels.get(sel_id) or str(sel_id)
                local = chave_local_evento(tipo, market, slug, nome_sel)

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
                        "collector": True,
                    },
                )
                await le.atualizar_features_grupo(tipo, local, dia_sem, hora, minuto)
                inserted += 1
                tem_inserts = True

            if tem_inserts:
                mercados_ok += 1

            agora_u = utc_now()
            if rk and pode_apostar_nesta_rodada(market, agora_u):
                snap = await compute_market_best_leg(
                    client,
                    market,
                    pesos,
                    gravar_historico_precos=False,
                    orderbook=ob,
                    incluir_livro_incompleto=True,
                )
                if snap and snap.get("round_opens_at"):
                    await db.upsert_abertura_registro_rodada(
                        market_id,
                        snap["round_opens_at"],
                        snap["tipo"],
                        snap["pergunta_evento"],
                        snap["duracao_evento"],
                        snap["title"],
                        snap["slug"],
                        snap["best_sel_id"],
                        snap["best_label"],
                        snap["best_score"],
                        json.dumps(snap["candidatos_top"], ensure_ascii=False),
                    )

        _stats["ticks"] += 1
        _stats["ultima_execucao"] = agora.isoformat()
        _stats["ultimo_inserted"] = inserted
        return {
            "ok": True,
            "inserted": inserted,
            "mercados": mercados_ok,
            "ts": agora.isoformat(),
        }
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.exception("market_collector tick")
        _stats["ultimo_erro"] = str(e)
        return {"ok": False, "inserted": inserted, "mercados": mercados_ok, "erro": str(e)}


def get_stats() -> dict:
    return dict(_stats)


async def collector_background_loop() -> None:
    """Loop para uso no processo do dashboard (sem bot Telegram)."""
    logger.info(
        "Coletor de mercado em background (intervalo %ss, mercados: %s).",
        COLLECTOR_INTERVAL_SEC,
        sorted(get_allowed_market_ids()),
    )
    try:
        while True:
            try:
                r = await run_collection_tick()
                if r.get("ok") and r.get("inserted", 0) > 0:
                    logger.debug(
                        "Coletor: +%s pontos de preço em %s mercados.",
                        r["inserted"],
                        r["mercados"],
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("collector_background_loop")
            await asyncio.sleep(COLLECTOR_INTERVAL_SEC)
    finally:
        await shutdown_collector()
