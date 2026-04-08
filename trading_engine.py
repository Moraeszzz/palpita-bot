"""
trading_engine.py — Motor de trading: coleta de ticks → score por perna → ordem BUY → verificação → aprendizado.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import database as db
import learning_engine as le
import strategies
from api_client import PrevisaoClient, preco_mid_lado_unico
from event_catalog import meta_tipo_evento as catalog_meta_tipo
from market_allowlist import get_allowed_market_ids, get_blocked_market_ids, event_type_for_market_id
from market_round import pode_apostar_nesta_rodada, round_opens_key, utc_now
from security import decrypt
from utils.event_local import chave_local_evento
from utils.market_resolution import (
    acerto_predicao as calc_acerto_predicao,
    label_for_selection,
    winning_selection_id_from_market,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "pct_banca_por_operacao": 2.5,
    "tipos_habilitados": ["rodovia", "rua", "bitcoin"],
    "pct_por_tipo": {},
}

CATEGORIA_TIPO: dict[str, str] = {}


async def _get_client(usuario: dict) -> Optional[PrevisaoClient]:
    try:
        api_key = decrypt(usuario["api_key_enc"])
        secret_key = decrypt(usuario["secret_key_enc"])
        return PrevisaoClient(api_key, secret_key)
    except Exception as e:
        logger.error("Falha ao decriptar chaves user %s: %s", usuario["telegram_id"], e)
        return None


def inferir_tipo_mercado(
    title: str,
    slug: str,
    categorias: list[dict] | None = None,
    market_id: Optional[int] = None,
) -> str:
    mapped = event_type_for_market_id(market_id)
    if mapped:
        return mapped
    title_lower = (title or "").lower()
    slug_lower = (slug or "").lower()
    blob = f"{title_lower} {slug_lower}"

    if any(k in blob for k in ["btc", "bitcoin", "cripto", "crypto"]):
        return "bitcoin"
    if "sobe" in title_lower and "desce" in title_lower:
        return "bitcoin"

    if any(
        k in blob
        for k in [
            "rodovia",
            "br-",
            "highway",
            "freeway",
            "via express",
            "pedágio",
            "pedagio",
            "autoestrada",
        ]
    ):
        return "rodovia"
    if "carros" in blob or "quantos carros" in blob:
        return "rodovia"

    if any(
        k in blob
        for k in [
            "passagens",
            "passagem",
            "rua",
            "avenida",
            "av.",
            "street",
            "calçada",
            "calcada",
            "calçadão",
            "calcadao",
            "pedestre",
        ]
    ):
        return "rua"
    return "rua"


_inferir_tipo = inferir_tipo_mercado


async def compute_market_best_leg(
    client: PrevisaoClient,
    market: dict,
    pesos: dict,
    *,
    gravar_historico_precos: bool = True,
    orderbook: Optional[dict] = None,
    incluir_livro_incompleto: bool = False,
) -> Optional[dict]:
    market_id = market["id"]
    title = market.get("title", "")
    slug = market.get("slug", "")
    tipo = inferir_tipo_mercado(title, slug, [], market_id=market_id)

    ob = orderbook if orderbook is not None else await client.get_orderbook(market_id=market_id, limit=10)
    if not ob or not ob.get("selections"):
        return None

    agora = utc_now()
    dia_sem = agora.weekday()
    hora = agora.hour
    minuto = agora.minute
    round_key = round_opens_key(market)

    sel_labels = {
        int(s["id"]): (s.get("label") or s.get("name") or "")
        for s in (market.get("selections") or [])
        if s.get("id") is not None
    }

    candidatos: list[dict] = []

    for sel in ob["selections"]:
        sel_id = sel["selectionId"]
        mid, bb_meta, ba_meta = preco_mid_lado_unico(sel)
        if mid is None:
            continue

        label = sel.get("name") or sel_labels.get(sel_id) or str(sel_id)
        local = chave_local_evento(tipo, market, slug, label)

        if gravar_historico_precos:
            await db.inserir_evento(
                tipo_evento=tipo,
                market_id=market_id,
                selection_id=sel_id,
                local=local,
                valor=float(mid),
                metadata={"titulo": title, "bid": bb_meta, "ask": ba_meta},
            )
            await le.atualizar_features_grupo(tipo, local, dia_sem, hora, minuto)

        bids = sel.get("bids", [])
        asks = sel.get("asks", [])
        if not bids or not asks:
            if not incluir_livro_incompleto:
                continue
            preco_atual = float(mid)
            best_bid = float(bb_meta) if bb_meta is not None else preco_atual
            best_ask = float(ba_meta) if ba_meta is not None else preco_atual
        else:
            best_bid = float(bids[0]["price"])
            best_ask = float(asks[0]["price"])
            preco_atual = (best_bid + best_ask) / 2

        eventos_rec = await db.buscar_eventos_recentes_por_local(tipo, local, limite=40)
        historico_rec = [e["valor"] for e in reversed(eventos_rec)]

        score, det, _dec = await strategies.analisar(
            tipo_evento=tipo,
            local=local,
            market_id=market_id,
            selection_id=sel_id,
            preco_atual=preco_atual,
            historico_recente=historico_rec,
            pesos=pesos,
        )

        merit = float(score)
        candidatos.append(
            {
                "merit": merit,
                "score": score,
                "det": det,
                "sel_id": sel_id,
                "best_bid": best_bid,
                "best_ask": best_ask,
                "label": label,
            }
        )

    if not candidatos:
        return None

    best = max(candidatos, key=lambda c: c["merit"])
    top = sorted(candidatos, key=lambda c: c["merit"], reverse=True)[:8]
    meta = catalog_meta_tipo(tipo)
    return {
        "tipo": tipo,
        "market_id": market_id,
        "title": title,
        "slug": slug,
        "round_opens_at": round_key,
        "pergunta_evento": meta["pergunta"],
        "duracao_evento": meta["duracao"],
        "best_sel_id": best["sel_id"],
        "best_label": best["label"],
        "best_score": float(best["score"]),
        "best_ask": best["best_ask"],
        "best_bid": best["best_bid"],
        "best_det": best["det"],
        "candidatos_top": [
            {"selection_id": c["sel_id"], "label": c["label"], "score": float(c["score"])}
            for c in top
        ],
    }


async def _enviar_ordem_compra(
    client: PrevisaoClient,
    usuario: dict,
    config: dict,
    tipo: str,
    market_id: int,
    round_key: str,
    snap: dict,
    stats_hoje: dict,
) -> Optional[list[dict]]:
    saldo = await client.get_brl_balance()
    if saldo <= 0:
        logger.warning("Saldo BRL zero ou indisponível.")
        return None

    baseline = float(config.get("pct_banca_por_operacao", DEFAULT_CONFIG["pct_banca_por_operacao"]))
    pct_map = config.get("pct_por_tipo") or {}
    if isinstance(pct_map, dict) and tipo in pct_map:
        baseline = float(pct_map[tipo])
    pct = max(0.0001, min(1.0, baseline / 100.0))
    valor_op = saldo * pct
    if valor_op < 0.01:
        return None
    if saldo < valor_op:
        logger.warning(
            "Saldo insuficiente: R$%.4f < R$%.4f (aposta %.2f%% da banca)",
            saldo,
            valor_op,
            pct * 100,
        )
        return None

    sel_id = snap["best_sel_id"]
    best_ask = snap["best_ask"]
    score = snap["best_score"]
    det = snap["best_det"]
    preco_limite = f"{best_ask:.2f}"
    shares = valor_op / float(preco_limite)
    amount_str = f"{shares:.2f}"

    resp = await client.create_limit_order(sel_id, "BUY", preco_limite, amount_str)
    if not resp:
        return None

    order_id = resp.get("id")
    logger.info(
        "Ordem BUY opensAt=%r: %s «%s» sel=%s preço=%s amount=%s score=%s order_id=%s",
        round_key,
        tipo,
        snap.get("best_label", sel_id),
        sel_id,
        preco_limite,
        amount_str,
        score,
        order_id,
    )

    gk = (det or {}).get("learning_grupo_key")
    op_id = await db.registrar_operacao(
        user_id=usuario["id"],
        market_id=market_id,
        selection_id=sel_id,
        evento=tipo,
        decisao="BUY",
        preco_entrada=float(preco_limite),
        amount=float(amount_str),
        score=score,
        estrategia=det.get("estrategia", tipo),
        round_opens_at=round_key,
        learning_grupo_key=gk,
    )

    await db.vincular_operacao_registro_rodada(
        market_id=market_id,
        round_opens_at=round_key,
        operacao_id=op_id,
    )

    stats_hoje["count"] = stats_hoje.get("count", 0) + 1
    return [
        {
            "op_id": op_id,
            "order_id": order_id,
            "tipo": tipo,
            "decisao": "BUY",
            "selection_id": sel_id,
            "preco": float(preco_limite),
            "score": score,
        }
    ]


async def _processar_mercado(
    client: PrevisaoClient,
    market: dict,
    usuario: dict,
    config: dict,
    pesos: dict,
    stats_hoje: dict,
) -> Optional[list[dict]]:
    # 1) Coleta: livro + histórico + scores (snap)
    market_id = market["id"]
    title = market.get("title", "")
    slug = market.get("slug", "")
    tipo = inferir_tipo_mercado(title, slug, [], market_id=market_id)
    if tipo not in config.get("tipos_habilitados", DEFAULT_CONFIG["tipos_habilitados"]):
        return None
    ob = await client.get_orderbook(market_id=market_id, limit=10)
    if not ob or not ob.get("selections"):
        return None
    agora = utc_now()
    round_key = round_opens_key(market) or ""
    ops_user = await db.listar_operacoes(usuario["id"], limite=120)
    if any(o["resultado"] is None and o["market_id"] == market_id for o in ops_user):
        return None
    if round_key:
        if await db.ja_apostou_na_rodada(usuario["id"], market_id, round_key):
            return None
    else:
        logger.warning(
            "Mercado %s sem opensAt/createdAt na API: deduplicação por rodada desativada.",
            market_id,
        )
    dentro_janela = pode_apostar_nesta_rodada(market, agora)
    snap = await compute_market_best_leg(
        client, market, pesos, gravar_historico_precos=True, orderbook=ob
    )
    if not snap:
        return None
    if dentro_janela and snap.get("round_opens_at"):
        await db.upsert_abertura_registro_rodada(
            snap["market_id"],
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
    if not dentro_janela:
        logger.debug(
            "Fora da janela de apostas (round %s): não envia ordem; histórico atualizado.",
            round_key,
        )
        return None
    # 2) Aposta → 3) registo (com learning_grupo_key em _enviar_ordem_compra)
    return await _enviar_ordem_compra(
        client, usuario, config, tipo, market_id, round_key, snap, stats_hoje
    )


def merge_usuario_config(usuario: dict, cfg_extra: Optional[dict] = None) -> dict:
    import json as _json

    config_raw = usuario.get("configuracoes", "{}")
    try:
        stored = _json.loads(config_raw)
    except Exception:
        stored = {}
    cfg = {**DEFAULT_CONFIG, **stored}
    if cfg_extra:
        cfg = {**cfg, **cfg_extra}
    return cfg


async def run_ciclo_usuario(
    usuario: dict, stats_hoje: dict, cfg_extra: Optional[dict] = None
) -> list[dict]:
    client = await _get_client(usuario)
    if not client:
        return []

    cfg = merge_usuario_config(usuario, cfg_extra)
    pesos = await db.get_pesos()

    try:
        allowed = get_allowed_market_ids()
        blocked = get_blocked_market_ids()
        if not allowed:
            return []

        todas_ops: list[dict] = []
        for market_id in sorted(allowed):
            if market_id in blocked:
                continue
            market = await client.get_market(market_id)
            if not market or market.get("status") != "OPEN":
                continue
            ops = await _processar_mercado(client, market, usuario, cfg, pesos, stats_hoje)
            if ops:
                todas_ops.extend(ops)

        return todas_ops
    finally:
        await client.close()


async def _resolver_operacao_resolved(
    client: PrevisaoClient,
    op: dict,
    market: dict,
    registros_rodada_fechados: set[tuple],
) -> dict:
    preco_saida = await client.get_mid_price(op["market_id"]) or 0.5
    preco_entrada = op["preco_entrada"]
    if op["decisao"] == "BUY":
        lucro_pct = (preco_saida - preco_entrada) / preco_entrada
    else:
        lucro_pct = (preco_entrada - preco_saida) / preco_entrada

    resultado = "WIN" if lucro_pct > 0 else "LOSS"
    lucro_brl = op["amount"] * preco_entrada * lucro_pct

    await db.resolver_operacao(op["id"], preco_saida, resultado, lucro_brl)
    await db.ajustar_peso(op["estrategia"], resultado == "WIN")

    gk = op.get("learning_grupo_key")
    if gk:
        await le.registrar_feedback_grupo(gk, resultado == "WIN")

    winner_id = winning_selection_id_from_market(market)
    sel_our = int(op["selection_id"])
    label_our = label_for_selection(market, sel_our)
    label_win = label_for_selection(market, winner_id) if winner_id is not None else None
    acerto = calc_acerto_predicao(resultado, sel_our, winner_id)
    meta = {
        "decisao": op.get("decisao"),
        "estrategia": op.get("estrategia"),
        "winner_from_api": winner_id is not None,
    }
    await db.registrar_historico_predicao_tipo(
        operacao_id=op["id"],
        user_id=op["user_id"],
        tipo_evento=op.get("evento") or "rua",
        market_id=op["market_id"],
        titulo_mercado=str(market.get("title") or ""),
        slug=str(market.get("slug") or ""),
        round_opens_at=op.get("round_opens_at"),
        selection_escolhida_id=sel_our,
        label_escolhida=label_our,
        selection_vencedora_id=winner_id,
        label_vencedora=label_win,
        score=float(op.get("score") or 0),
        preco_entrada=float(preco_entrada),
        preco_saida=float(preco_saida),
        lucro=float(lucro_brl),
        resultado_financeiro=resultado,
        acerto_predicao=acerto,
        metadata=meta,
    )

    rk_f = (op.get("round_opens_at") or round_opens_key(market) or "").strip()
    kreg = (op["market_id"], rk_f)
    if kreg not in registros_rodada_fechados:
        registros_rodada_fechados.add(kreg)
        ev_t = op.get("evento") or inferir_tipo_mercado(
            str(market.get("title") or ""),
            str(market.get("slug") or ""),
            [],
            market_id=int(op["market_id"]),
        )
        cm = catalog_meta_tipo(ev_t)
        await db.fechar_registro_rodada_resolucao(
            op["market_id"],
            op.get("round_opens_at") or round_opens_key(market),
            ev_t,
            cm["pergunta"],
            cm["duracao"],
            str(market.get("title") or ""),
            str(market.get("slug") or ""),
            winner_id,
            label_win,
        )

    logger.info("Operação %s resolvida: %s lucro=%.4f BRL", op["id"], resultado, lucro_brl)
    return {**op, "resultado": resultado, "lucro": lucro_brl}


async def _resolver_operacao_cancelled(op: dict, market: dict) -> None:
    await db.resolver_operacao(op["id"], op["preco_entrada"], "CANCELLED", 0)
    await db.registrar_historico_predicao_tipo(
        operacao_id=op["id"],
        user_id=op["user_id"],
        tipo_evento=op.get("evento") or "rua",
        market_id=op["market_id"],
        titulo_mercado=str(market.get("title") or ""),
        slug=str(market.get("slug") or ""),
        round_opens_at=op.get("round_opens_at"),
        selection_escolhida_id=int(op["selection_id"]),
        label_escolhida=label_for_selection(market, int(op["selection_id"])),
        selection_vencedora_id=None,
        label_vencedora=None,
        score=float(op.get("score") or 0),
        preco_entrada=float(op["preco_entrada"]),
        preco_saida=float(op["preco_entrada"]),
        lucro=0.0,
        resultado_financeiro="CANCELLED",
        acerto_predicao="INDETERMINADO",
        metadata={"decisao": op.get("decisao"), "estrategia": op.get("estrategia")},
    )


async def verificar_posicoes_abertas(usuario: dict) -> list[dict]:
    client = await _get_client(usuario)
    if not client:
        return []

    try:
        operacoes = await db.listar_operacoes(usuario["id"], limite=50)
        ops_abertas = [o for o in operacoes if o["resultado"] is None]

        resolvidas: list[dict] = []
        registros_rodada_fechados: set[tuple] = set()
        for op in ops_abertas:
            market = await client.get_market(op["market_id"])
            if not market:
                continue

            status_mercado = market.get("status", "")

            if status_mercado == "RESOLVED":
                resolvidas.append(
                    await _resolver_operacao_resolved(
                        client, op, market, registros_rodada_fechados
                    )
                )
            elif status_mercado == "CANCELLED":
                await _resolver_operacao_cancelled(op, market)

        return resolvidas
    finally:
        await client.close()
