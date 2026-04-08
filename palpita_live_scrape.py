"""
Scraper opcional da página web «live» Palpita (HTML).

Política padrão (alinhada à coleta principal):
  • Dados do mercado (market_id): GET API pública (`/markets`, `/orderbook`, etc.).
  • Scrape da página `/live` só para **metadata.valueFinal** quando a API ainda não o expõe
    (`fetch_valuefinal_from_live_pages`, `PALPITA_VALUEFINAL_*`).

Scrape da **contagem** na página live (não é valueFinal) — snapshot do hub, fallback no
watcher RESOLVED, analyzer — só se `PALPITA_SNAPSHOT_SCRAPE=1` (default **desligado**).

`PALPITA_LIVE_SCRAPE=1` (default ligado): pedidos de contagem com `force=False` respeitam
este interruptor; rotas `force=True` de valueFinal não dependem dele.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Optional

import aiohttp
from bs4 import BeautifulSoup

from api_client import REQUEST_TIMEOUT
from palpita_contagem import contagem_busca_profunda_api

logger = logging.getLogger(__name__)

_SCRAPE_ENABLED = os.environ.get("PALPITA_LIVE_SCRAPE", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Snapshot do hub: tentativas por URL (rede intermitente / HTML ainda a hidratar).
_SNAPSHOT_RETRIES = max(1, int(os.environ.get("PALPITA_SNAPSHOT_SCRAPE_RETRIES", "2")))


def scrape_contagem_from_live_pages_enabled() -> bool:
    """
    Contagem via HTML `/live` (opcional). valueFinal usa sempre os fluxos dedicados
    (`fetch_valuefinal_from_live_pages`), independentemente disto.
    """
    return os.environ.get("PALPITA_SNAPSHOT_SCRAPE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def live_page_base_urls() -> list[str]:
    """
    Origens da app web (página /live/...), equivalente ao que o browser carrega no Network.
    Inclui app.previsao.io e app.palpita.io — o JSON com valueFinal pode vir de qualquer.
    """
    raw = os.environ.get("PALPITA_LIVE_PAGE_BASES", "").strip()
    if raw:
        bases = [b.strip().rstrip("/") for b in raw.split(",") if b.strip()]
        if bases:
            return bases
    return ["https://app.palpita.io", "https://app.previsao.io"]

# Caminho DOM (DevTools) onde a Palpita mostra o dígito grande da contagem ao vivo:
# /html/body/main/div/div[2]/div/div[1]/div/div/div/div[2]/div[1]/div/div[1]/div
# Índices 1-based entre irmãos `div` diretos, a partir de <main>.
_PALPITA_CONTAGEM_LIVE_DIV_PATH: tuple[int, ...] = (1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1)


def _nth_direct_child_div(parent: Any, n: int) -> Any:
    """n é 1-based; só filhos diretos com tag div."""
    if parent is None or n < 1:
        return None
    divs = [c for c in parent.children if getattr(c, "name", None) == "div"]
    if len(divs) < n:
        return None
    return divs[n - 1]


def _extrair_inteiro_de_texto(s: str) -> Optional[int]:
    s = (s or "").strip()
    if not s:
        return None
    m = re.search(r"\b(\d{1,5})\b", s)
    if not m:
        return None
    try:
        n = int(m.group(1))
        if 0 <= n <= 99999:
            return n
    except ValueError:
        pass
    return None


def extrair_contagem_xpath_palpita_live(html: str) -> Optional[int]:
    """
    Lê o nó indicado pelo XPath da página live (estrutura típica Next/React).
    Falha silenciosamente se o layout mudar.
    """
    if not html or len(html) < 12:
        return None
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None
    main = soup.find("main")
    if main is None:
        return None
    el: Any = main
    for idx in _PALPITA_CONTAGEM_LIVE_DIV_PATH:
        el = _nth_direct_child_div(el, idx)
        if el is None:
            return None
    text = el.get_text(separator=" ", strip=True)
    n = _extrair_inteiro_de_texto(text)
    if n is not None:
        logger.debug("Contagem via DOM (XPath Palpita live): %s", n)
    return n


def _deep_find_count(obj: Any, depth: int = 0) -> Optional[int]:
    if depth > 14:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in (
                "currentcount",
                "current_count",
                "contagematual",
                "contagem_atual",
                "finalcount",
                "detectedcount",
                "livecount",
                "vehiclecount",
                "metriccount",
                "valuefinal",
                "valueneeded",
            ) and isinstance(v, (int, float)):
                n = int(v)
                if 0 <= n <= 99999:
                    return n
            r = _deep_find_count(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for x in obj[:80]:
            r = _deep_find_count(x, depth + 1)
            if r is not None:
                return r
    return None


def live_page_candidate_urls(market_id: int, slug: str = "") -> list[str]:
    """
    Várias rotas e hosts (Palpita / Previsao) que o app pode servir; slug errado ou falta
    de barra final às vezes devolvem página sem dados noutra variante.
    """
    mid = int(market_id)
    s = (slug or "").strip()
    seen: set[str] = set()
    out: list[str] = []
    for base in live_page_base_urls():
        raw: list[str] = []
        if s:
            raw.extend(
                (
                    f"{base}/live/{mid}-market/{s}",
                    f"{base}/live/{mid}-market/{s}/",
                )
            )
        raw.extend((f"{base}/live/{mid}-market", f"{base}/live/{mid}-market/"))
        for u in raw:
            if u not in seen:
                seen.add(u)
                out.append(u)
    return out


def _json_dicts_from_html_scripts(html: str) -> list[dict[str, Any]]:
    """Extrai objectos JSON de scripts (Next.js e blocos application/json)."""
    found: list[dict[str, Any]] = []

    def push_raw(text: str) -> None:
        text = text.strip()
        if len(text) < 2 or text[0] not in "{[":
            return
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return
        if isinstance(data, dict):
            found.append(data)
        elif isinstance(data, list):
            for x in data[:40]:
                if isinstance(x, dict):
                    found.append(x)

    for m in re.finditer(
        r'<script[^>]*id=["\']__NEXT_DATA__["\'][^>]*>([\s\S]*?)</script>',
        html,
        re.I,
    ):
        push_raw(m.group(1))

    for m in re.finditer(
        r'<script[^>]+type=["\']application/(?:json|ld\+json)["\'][^>]*>([\s\S]*?)</script>',
        html,
        re.I,
    ):
        push_raw(m.group(1))

    return found


def _iter_valuefinal_candidates(text: str) -> list[tuple[int, int]]:
    """
    Captura valueFinal em formatos típicos do Network/HTML:
    - "valueFinal":348
    - \"valueFinal\":348
    - valueFinal=348
    Retorna lista de (posição_no_texto, valor).
    """
    out: list[tuple[int, int]] = []
    if not text:
        return out
    patterns = (
        r'"valueFinal"\s*:\s*(\d{1,5})',
        r'\\"valueFinal\\"\s*:\s*(\d{1,5})',
        r"valueFinal\s*[:=]\s*(\d{1,5})",
    )
    for pat in patterns:
        for m in re.finditer(pat, text):
            try:
                n = int(m.group(1))
            except ValueError:
                continue
            if 0 <= n <= 99999:
                out.append((m.start(), n))
    out.sort(key=lambda x: x[0])
    return out


def extrair_apenas_valuefinal_do_html(html: str) -> Optional[int]:
    """
    Só `metadata.valueFinal` (contagem oficial ao encerrar), nunca `valueNeeded`
    (limiar «Mais de / Até» — pode diferir, ex.: 346 vs 384).
    Usado após RESOLVED quando o HTML/JSON ainda não hidratou valueFinal na 1.ª GET.
    """
    if not html or len(html) < 12:
        return None
    for pos, n in _iter_valuefinal_candidates(html):
        start = max(0, pos - 12000)
        block = html[start : pos + 180]
        bl = block.lower()
        if (
            "carscountstreaming" in bl
            or "live.people.count" in block
            or "oracore" in bl
            or "streaming3" in bl
            or "streamurl" in bl
            or "bitcoin" in bl
            or "btcprice" in bl
            or "/bitcoin" in bl
            or "cryptocurrency" in bl
        ):
            return n
    return None


def _deep_find_metadata_valuefinal(obj: Any, depth: int = 0) -> Optional[int]:
    """Primeiro `metadata.valueFinal` no JSON (mercado único na página live)."""
    if depth > 22:
        return None
    if isinstance(obj, dict):
        meta = obj.get("metadata")
        if isinstance(meta, dict) and "valueFinal" in meta:
            v = meta.get("valueFinal")
            if isinstance(v, (int, float)):
                n = int(v)
                if 0 <= n <= 99999:
                    return n
        for v in obj.values():
            r = _deep_find_metadata_valuefinal(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for x in obj[:120]:
            r = _deep_find_metadata_valuefinal(x, depth + 1)
            if r is not None:
                return r
    return None


def extrair_valuefinal_de_metadata_json(html: str) -> Optional[int]:
    """
    Fallback quando o modo estrito falha (ex.: Bitcoin sem carsCountStreaming no HTML):
    percorre __NEXT_DATA__ / scripts JSON e lê metadata.valueFinal.
    """
    if not html or len(html) < 12:
        return None
    for blob in _json_dicts_from_html_scripts(html):
        n = _deep_find_metadata_valuefinal(blob)
        if n is not None:
            return n
    return None


def extrair_valuefinal_do_html(html: str) -> Optional[int]:
    """
    Next.js Flight / RSC (`self.__next_f.push`): `initialData.metadata` pode incluir
    `valueFinal` (contagem ao vivo quando o SSR a hidrata) ou só `valueNeeded`
    (limite «Até / Mais de X» — mesmo número da linha de aposta quando valueFinal
    ainda não veio no HTML).
    """
    if not html or len(html) < 12:
        return None
    if "carsCountStreaming" not in html and "live.people.count" not in html:
        return None

    def pick_from_chunk(chunk: str) -> Optional[int]:
        mm = re.search(r'"valueFinal"\s*:\s*(\d{1,5})', chunk)
        if mm:
            try:
                n = int(mm.group(1))
                if 0 <= n <= 99999:
                    return n
            except ValueError:
                pass
        mm = re.search(r'"valueNeeded"\s*:\s*(\d{1,5})', chunk)
        if mm:
            try:
                n = int(mm.group(1))
                if 0 <= n <= 99999:
                    return n
            except ValueError:
                pass
        return None

    anchor = "live.people.count"
    if anchor in html:
        for m in re.finditer(re.escape(anchor), html):
            n = pick_from_chunk(html[max(0, m.start() - 4000) : m.start() + 12000])
            if n is not None:
                return n
    if "carsCountStreaming" in html:
        for m in re.finditer("carsCountStreaming", html):
            n = pick_from_chunk(html[max(0, m.start() - 2000) : m.start() + 15000])
            if n is not None:
                return n

    for m in re.finditer(r'"valueFinal"\s*:\s*(\d{1,5})', html):
        start = max(0, m.start() - 8000)
        block = html[start : m.end() + 120]
        if "carsCountStreaming" in block or "live.people.count" in block:
            try:
                n = int(m.group(1))
                if 0 <= n <= 99999:
                    return n
            except ValueError:
                pass

    for m in re.finditer(r'"valueNeeded"\s*:\s*(\d{1,5})', html):
        start = max(0, m.start() - 8000)
        block = html[start : m.end() + 120]
        if "carsCountStreaming" not in block and "live.people.count" not in block:
            continue
        if '"valueFinal"' in block:
            continue
        try:
            n = int(m.group(1))
            if 0 <= n <= 99999:
                return n
        except ValueError:
            pass
    return None


def extrair_contagem_de_html(html: str) -> Optional[int]:
    """Extrai um inteiro plausível de «contagem atual» (ou «actual» no HTML) a partir do HTML bruto."""
    if not html or len(html) < 12:
        return None

    vf = extrair_apenas_valuefinal_do_html(html)
    if vf is not None:
        return vf
    vf = extrair_valuefinal_do_html(html)
    if vf is not None:
        return vf

    dom_n = extrair_contagem_xpath_palpita_live(html)
    if dom_n is not None:
        return dom_n

    for rx in (
        re.compile(r"(?is)contagem\s+(?:atual|actual)(?:[^0-9]|<[^>]+>){0,120}?(\d{1,5})"),
        re.compile(r"(?is)current\s*count(?:[^0-9]|<[^>]+>){0,80}?(\d{1,5})"),
    ):
        m = rx.search(html)
        if m:
            try:
                n = int(m.group(1))
                if 0 <= n <= 99999:
                    return n
            except ValueError:
                pass

    for needle in (
        "CONTAGEM ATUAL",
        "CONTAGEM ACTUAL",
        "Contagem atual",
        "Contagem atual",
        "contagem atual",
        "contagem atual",
    ):
        idx = html.find(needle)
        if idx != -1:
            chunk = html[idx : idx + 2500]
            after = chunk[len(needle) :]
            for m in re.finditer(r"\b(\d{1,5})\b", after):
                try:
                    n = int(m.group(1))
                    if 0 <= n <= 99999:
                        return n
                except ValueError:
                    pass

    for pat in (
        r"currentCount[\"']?\s*[:=]\s*(\d{1,5})",
        r"\"currentCount\"\s*:\s*(\d{1,5})",
        r"liveCount[\"']?\s*[:=]\s*(\d{1,5})",
        r"contagemAtual[\"']?\s*[:=]\s*(\d{1,5})",
        r"data-contagem[\"']?\s*=\s*[\"'](\d{1,5})[\"']",
    ):
        m = re.search(pat, html, re.I)
        if m:
            try:
                n = int(m.group(1))
                if 0 <= n <= 99999:
                    return n
            except ValueError:
                continue

    for blob in _json_dicts_from_html_scripts(html):
        n = _deep_find_count(blob)
        if n is not None:
            return n
        prof = contagem_busca_profunda_api(blob)
        if prof is not None:
            return prof

    return None


async def fetch_html_live_page(
    session: aiohttp.ClientSession,
    url: str,
    *,
    force: bool = False,
) -> Optional[str]:
    """
    GET HTML da rota `/live/...` (Next.js). `force=True` ignora PALPITA_LIVE_SCRAPE=0.
    """
    if not force and not _SCRAPE_ENABLED:
        return None
    try:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
            "Cache-Control": "no-cache",
        }
        async with session.get(
            url, headers=headers, allow_redirects=True, timeout=REQUEST_TIMEOUT
        ) as resp:
            if resp.status != 200:
                logger.debug("fetch_html live HTTP %s %s", resp.status, url[:96])
                return None
            return await resp.text(encoding="utf-8", errors="replace")
    except Exception:
        logger.debug("fetch_html live falhou (rede) %s", url[:96], exc_info=True)
        return None


async def fetch_contagem_live_page(
    session: aiohttp.ClientSession,
    url: str,
    *,
    force: bool = False,
) -> Optional[int]:
    """
    GET da página live; devolve contagem se encontrada.
    `force=True` ignora PALPITA_LIVE_SCRAPE=0 (usado pelo snapshot do hub para não ficar sem número).
    """
    html = await fetch_html_live_page(session, url, force=force)
    if not html:
        return None
    n = extrair_contagem_de_html(html)
    if n is not None:
        logger.info("Scrape página live: contagem=%s (%s)", n, url[:100])
    return n


async def fetch_valuefinal_from_live_pages(
    session: aiohttp.ClientSession,
    market_id: int,
    slug: str = "",
    *,
    force: bool = True,
) -> Optional[int]:
    """
    Após RESOLVED: `metadata.valueFinal` pode só aparecer no HTML/RSC segundos depois
    (equivalente a F5 no browser). Várias URLs e rondas com pausa; só aceita valueFinal estrito.
    """
    urls = live_page_candidate_urls(market_id, slug)
    s_low = (slug or "").lower()
    is_bitcoin = "bitcoin" in s_low or "btc" in s_low
    rounds = max(1, int(os.environ.get("PALPITA_VALUEFINAL_SCRAPE_ROUNDS", "5")))
    if is_bitcoin:
        rounds = max(
            rounds,
            max(1, int(os.environ.get("PALPITA_VALUEFINAL_SCRAPE_ROUNDS_BITCOIN", "9"))),
        )
    pause = max(0.5, float(os.environ.get("PALPITA_VALUEFINAL_SCRAPE_DELAY_SEC", "3.5")))
    if is_bitcoin:
        pause = max(pause, float(os.environ.get("PALPITA_VALUEFINAL_SCRAPE_DELAY_BITCOIN_SEC", "4.0")))
    for r in range(rounds):
        for url in urls:
            html = await fetch_html_live_page(session, url, force=force)
            if not html:
                continue
            vf = extrair_apenas_valuefinal_do_html(html)
            if vf is None:
                vf = extrair_valuefinal_de_metadata_json(html)
            if vf is not None:
                logger.info(
                    "valueFinal (HTML) após resolução: %s (market_id=%s %s)",
                    vf,
                    market_id,
                    url[:88],
                )
                return vf
        if r + 1 < rounds:
            await asyncio.sleep(pause)
    return None


async def fetch_contagem_live_pages_for_snapshot(
    session: aiohttp.ClientSession,
    market_id: int,
    slug: str = "",
    *,
    force: bool = True,
) -> Optional[int]:
    """
    Para o hub: tenta várias URLs `/live/...`, com retries e coleta forçada
    (não depende de PALPITA_LIVE_SCRAPE).
    """
    urls = live_page_candidate_urls(market_id, slug)
    attempts = _SNAPSHOT_RETRIES
    for url in urls:
        for attempt in range(attempts):
            n = await fetch_contagem_live_page(session, url, force=force)
            if n is not None:
                return n
            if attempt + 1 < attempts:
                await asyncio.sleep(0.35 * (attempt + 1))
    logger.debug(
        "Snapshot: contagem não encontrada no HTML após %s URLs × %s tentativas (market_id=%s)",
        len(urls),
        attempts,
        market_id,
    )
    return None


async def fetch_contagem_live_page_url(url: str, *, force: bool = False) -> Optional[int]:
    """Sessão HTTP própria — para uso a partir do watcher sem passar ClientSession."""
    if not force and not _SCRAPE_ENABLED:
        return None
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            return await fetch_contagem_live_page(session, url, force=force)
    except Exception:
        logger.exception("fetch_contagem_live_page_url")
        return None
