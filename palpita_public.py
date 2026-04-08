"""
Cliente HTTP público (sem autenticação) para a API Palpita.io / Previsao.io.

Documentação: https://app.palpita.io/docs#tag/public

Base configurável por PALPITA_PUBLIC_API_BASE (default: https://app.palpita.io/api/v1).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import aiohttp

from api_client import REQUEST_TIMEOUT, _normalize_orderbook, _unwrap_api_payload
from oracore_count import fetch_oracore_official_count
from palpita_contagem import contagem_atual_mercado_aberto
from palpita_live_scrape import (
    fetch_contagem_live_pages_for_snapshot,
    scrape_contagem_from_live_pages_enabled,
)

logger = logging.getLogger(__name__)

DEFAULT_PUBLIC_BASE = "https://app.palpita.io/api/v1"


def public_api_base() -> str:
    return (os.environ.get("PALPITA_PUBLIC_API_BASE") or DEFAULT_PUBLIC_BASE).rstrip("/")


def live_url_palpita(market_id: int, slug: str = "") -> str:
    """URL da página live (contagem animada); não confundir com a API REST."""
    mid = int(market_id)
    s = (slug or "").strip()
    if s:
        return f"https://app.palpita.io/live/{mid}-market/{s}"
    return f"https://app.palpita.io/live/{mid}-market"


async def _get_json(
    session: aiohttp.ClientSession, path: str, params: Optional[dict[str, Any]] = None
) -> Any:
    url = f"{public_api_base()}{path}"
    headers = {"Accept": "application/json"}
    try:
        async with session.get(url, headers=headers, params=params or {}) as resp:
            data = await resp.json(content_type=None)
            if resp.status != 200:
                logger.warning("Palpita público GET %s → %s: %s", path, resp.status, data)
                return None
            return data
    except (aiohttp.ClientError, aiohttp.ClientResponseError) as e:
        logger.warning("Palpita público GET %s falhou: %s", path, e)
        return None


def tipo_evento_principal(
    title: str, slug: str, market_id: Optional[int] = None
) -> Optional[str]:
    """Mapeia título/slug do mercado para rua | bitcoin | rodovia (três eventos recorrentes)."""
    if market_id is not None:
        try:
            from market_allowlist import event_type_for_market_id

            ov = event_type_for_market_id(int(market_id))
            if ov in ("rua", "bitcoin", "rodovia"):
                return ov
        except (TypeError, ValueError, ImportError):
            pass
    t = (title or "").lower()
    s = (slug or "").lower()
    # Bitcoin — Palpita às vezes usa «BTC» no título/slug sem a palavra «bitcoin».
    if (
        ("bitcoin" in t and ("5 minutos" in t or "5 min" in t))
        or "bitcoin-5-minutos" in s
        or ("btc" in t and ("5 minutos" in t or "5 min" in t))
        or (
            "btc" in s
            and ("5-min" in s or "5min" in s or "minutos" in s or "minuto" in s)
        )
        or (s.startswith("btc-") or s.startswith("btc_"))
    ):
        return "bitcoin"
    # Rua — títulos/slugs variam; exige «rua» e pistas de duração 4m40 / 280s ou slug típico.
    if (
        ("rua" in t and ("4m 40" in t or "4 minutos e 40" in t or "4 minutos" in t or "280" in t or "4m" in t))
        or "rua-4m-40" in s
        or "rua-4m" in s
        or (s.startswith("rua-") and "4m" in s)
    ):
        return "rua"
    if ("rodovia" in t and "5 minutos" in t and "carros" in t) or (
        "rodovia" in s and "5-minutos" in s and "carros" in s
    ):
        return "rodovia"
    if "rodovia" in t and "carros" in t:
        return "rodovia"
    return None


async def list_open_markets_all_pages(
    session: aiohttp.ClientSession,
    *,
    per_page: int = 50,
    max_pages: int = 25,
) -> list[dict[str, Any]]:
    """Percorre todas as páginas de mercados OPEN (como GET /markets)."""
    all_items: list[dict[str, Any]] = []
    page = 1
    while page <= max_pages:
        raw = await _get_json(
            session,
            "/markets",
            {"page": page, "limit": per_page, "status": "OPEN"},
        )
        inner = _unwrap_api_payload(raw)
        if not isinstance(inner, dict):
            break
        items = inner.get("items")
        if not isinstance(items, list):
            break
        all_items.extend(items)
        total_pages = int(inner.get("totalPages") or 1)
        if page >= total_pages:
            break
        page += 1
    return all_items


def pick_latest_market_id_per_tipo(items: list[dict[str, Any]]) -> dict[str, int]:
    """Para cada tipo principal, escolhe o mercado com maior id (rodada mais recente)."""
    try:
        from market_allowlist import get_blocked_market_ids

        blocked = get_blocked_market_ids()
    except ImportError:
        blocked = frozenset()
    best: dict[str, tuple[int, dict]] = {}
    for m in items:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        if mid is None:
            continue
        try:
            mid_i = int(mid)
        except (TypeError, ValueError):
            continue
        if mid_i in blocked:
            continue
        tipo = tipo_evento_principal(
            str(m.get("title") or ""),
            str(m.get("slug") or ""),
            market_id=mid_i,
        )
        if not tipo:
            continue
        cur = best.get(tipo)
        if cur is None or mid_i > cur[0]:
            best[tipo] = (mid_i, m)
    return {tipo: best[tipo][0] for tipo in best}


async def get_market(session: aiohttp.ClientSession, market_id: int) -> Optional[dict[str, Any]]:
    raw = await _get_json(session, f"/markets/{int(market_id)}")
    inner = _unwrap_api_payload(raw)
    return inner if isinstance(inner, dict) else None


async def get_orderbook_with_meta(
    session: aiohttp.ClientSession, market_id: int, limit: int = 15
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """
    GET /orderbook?marketId=&limit= — devolve (meta, livro normalizado).
    meta: version, updatedAt, slug, … conforme resposta da API.
    """
    raw = await _get_json(
        session,
        "/orderbook",
        {"marketId": int(market_id), "limit": max(1, min(int(limit), 50))},
    )
    inner = _unwrap_api_payload(raw)
    if not isinstance(inner, dict):
        return None, None
    meta = {
        k: inner.get(k)
        for k in ("marketId", "slug", "version", "updatedAt", "limit")
        if k in inner
    }
    norm = _normalize_orderbook(inner)
    return (meta or None), norm


def enrich_orderbook_with_market(market: dict[str, Any], ob: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Acrescenta label, code e impliedProb de cada seleção ao livro normalizado."""
    if not ob:
        return None
    by_id = {int(s["id"]): s for s in (market.get("selections") or []) if s.get("id") is not None}
    for sel in ob.get("selections") or []:
        sid = sel.get("selectionId")
        if sid is None:
            continue
        try:
            meta = by_id.get(int(sid))
        except (TypeError, ValueError):
            meta = None
        if meta:
            sel["label"] = meta.get("label") or sel.get("label") or ""
            sel["code"] = meta.get("code") or ""
            sel["impliedProb"] = meta.get("impliedProb")
            sel["colorRgb"] = meta.get("colorRgb")
    return ob


async def build_snapshot(
    eventos_template: list[dict[str, Any]],
    *,
    orderbook_limit: int = 12,
) -> dict[str, Any]:
    """
    Lista mercados, identifica os três eventos, para cada um: GET /markets/{id} + GET /orderbook.
    `eventos_template`: mesma forma que EVENTOS_PRINCIPAIS em hub_routes (id, titulo, duracao_label, pergunta).
    """
    import time

    t0 = time.time()
    out_eventos: list[dict[str, Any]] = []
    avisos: list[str] = []

    orden_tipo = ["rua", "bitcoin", "rodovia"]
    static_by_tipo = {e["id"]: e for e in eventos_template}

    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        items = await list_open_markets_all_pages(session)
        ids_por_tipo = pick_latest_market_id_per_tipo(items)

        for tipo in orden_tipo:
            base = dict(static_by_tipo[tipo])
            mid = ids_por_tipo.get(tipo)
            if mid is None:
                avisos.append(f"Mercado «{base['titulo']}» não encontrado na listagem OPEN da API.")
                base["palpita"] = None
                out_eventos.append(base)
                continue

            mercado = await get_market(session, mid)
            meta_ob, ob = await get_orderbook_with_meta(session, mid, limit=orderbook_limit)
            if mercado:
                ob = enrich_orderbook_with_market(mercado, ob)
            else:
                avisos.append(f"GET /markets/{mid} ({tipo}) não devolveu dados.")
            slug = (mercado or {}).get("slug") or ""
            live_url = live_url_palpita(mid, slug)
            contagem_atual: Optional[int] = None
            contagem_fonte: Optional[str] = None
            if mercado:
                oc = fetch_oracore_official_count(mercado)
                if oc is not None:
                    contagem_atual = oc
                    contagem_fonte = "oracore"
                if contagem_atual is None:
                    contagem_atual = contagem_atual_mercado_aberto(mercado)
                    if contagem_atual is not None:
                        contagem_fonte = "api"
            slug_scrape = (mercado or {}).get("slug") or ""
            if contagem_atual is None and scrape_contagem_from_live_pages_enabled():
                try:
                    # force=True: ignora PALPITA_LIVE_SCRAPE=0; várias URLs + retries em palpita_live_scrape
                    scrape = await fetch_contagem_live_pages_for_snapshot(
                        session, mid, slug_scrape, force=True
                    )
                except Exception:
                    logger.debug("snapshot: scrape contagem live falhou", exc_info=True)
                    scrape = None
                if scrape is not None:
                    contagem_atual = scrape
                    contagem_fonte = "live_page"
            base["palpita"] = {
                "market_id": mid,
                "live_url": live_url,
                "mercado": mercado,
                "orderbook_meta": meta_ob,
                "orderbook": ob,
                "contagem_atual": contagem_atual,
                "contagem_atual_fonte": contagem_fonte,
            }
            if mercado:
                base["titulo"] = mercado.get("title") or base["titulo"]
            out_eventos.append(base)

    return {
        "fonte": public_api_base(),
        "docs_orderbook": "https://app.palpita.io/docs#tag/public/GET/orderbook",
        "atualizado_em": time.time(),
        "latencia_ms": int((time.time() - t0) * 1000),
        "eventos": out_eventos,
        "avisos": avisos,
    }
