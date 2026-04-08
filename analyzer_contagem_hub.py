"""
Contagem ao vivo alinhada ao hub Palpita: Oracore (GET /count) quando o stream é Oracore;
senão `palpita_contagem` (API). Scrape `/live` para contagem só se PALPITA_SNAPSHOT_SCRAPE=1.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import aiohttp

from api_client import REQUEST_TIMEOUT
from palpita_api import tipo_evento_rua
from palpita_contagem import (
    _mercado_aberto_stream,
    _mercado_stream_contagem_live,
    contagem_atual_mercado_aberto,
    int_ok,
)
from oracore_count import fetch_oracore_official_count, oracore_count_base_url
from palpita_live_scrape import (
    fetch_contagem_live_pages_for_snapshot,
    scrape_contagem_from_live_pages_enabled,
)

logger = logging.getLogger(__name__)


def _run_coro(coro):
    """Executa corrotina a partir de código síncrono (loop OpenCV)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


async def _scrape_live_if_needed(market: dict[str, Any]) -> Optional[int]:
    mid = int(market["id"])
    slug = (market.get("slug") or "") or ""
    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        return await fetch_contagem_live_pages_for_snapshot(session, mid, slug, force=True)


def contagem_atual_estilo_hub(market: dict[str, Any]) -> tuple[Optional[int], str]:
    """
    Devolve (contagem, fonte): prioridade Oracore (GET …/count) → API Palpita → página /live.
    """
    from palpita_api import limiar_mais_de_ate

    if oracore_count_base_url(market) is not None:
        n_oc = fetch_oracore_official_count(market)
        if n_oc is not None:
            return n_oc, "oracore"

    n_api = contagem_atual_mercado_aberto(market)
    meta = market.get("metadata") if isinstance(market.get("metadata"), dict) else {}
    vn = int_ok(meta.get("valueNeeded")) if meta else None
    lim = limiar_mais_de_ate(market)

    def _mercado_rua_ou_stream_url(market: dict[str, Any]) -> bool:
        """OPEN Rua (título/slug) ou stream Oracore — mesmo sem liveType antigo na API."""
        if _mercado_aberto_stream(market):
            return True
        if str(market.get("status", "")).upper() != "OPEN":
            return False
        if tipo_evento_rua(str(market.get("title") or ""), str(market.get("slug") or "")):
            return True
        meta = market.get("metadata") if isinstance(market.get("metadata"), dict) else {}
        su = str(meta.get("streamUrl") or meta.get("stream_url") or "").lower()
        return "oracore" in su or "streaming3" in su

    igual_ao_limiar = False
    if n_api is not None and vn is not None and n_api == vn and _mercado_stream_contagem_live(market):
        igual_ao_limiar = True
    if n_api is not None and lim is not None and n_api == lim and _mercado_stream_contagem_live(market):
        igual_ao_limiar = True

    precisa_scrape = scrape_contagem_from_live_pages_enabled() and _mercado_rua_ou_stream_url(
        market
    ) and (n_api is None or n_api == 0 or igual_ao_limiar)

    if precisa_scrape:
        try:
            n2 = _run_coro(_scrape_live_if_needed(market))
        except Exception:
            logger.debug("scrape contagem analyzer", exc_info=True)
            n2 = None
        if n2 is not None:
            return n2, "live_page"

    if n_api is not None:
        return n_api, "api"
    return None, "—"


def atualizar_mercado_e_contagem(market_id: int) -> tuple[Optional[dict[str, Any]], Optional[int], str]:
    """
    GET /markets/{id} fresco e contagem (API + scrape se preciso).
    """
    from palpita_api import fetch_market

    m = fetch_market(market_id)
    if not m:
        return None, None, "erro"
    n, src = contagem_atual_estilo_hub(m)
    return m, n, src
