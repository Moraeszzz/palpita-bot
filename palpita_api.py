"""
API pública Palpita (somente leitura) — horários e stream do mercado «Rua».
Compatível com o envelope { success, data } da API v1.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

import requests

DEFAULT_PUBLIC_BASE = "https://app.palpita.io/api/v1"


def public_api_base() -> str:
    return (os.environ.get("PALPITA_PUBLIC_API_BASE") or DEFAULT_PUBLIC_BASE).rstrip("/")


def unwrap_api_payload(payload: Any) -> Any:
    if payload is None or not isinstance(payload, dict):
        return payload
    if payload.get("success") is False:
        return payload
    if "data" in payload:
        return payload["data"]
    return payload


def parse_iso_datetime(s: Optional[str]) -> Optional[datetime]:
    if not s or not isinstance(s, str):
        return None
    t = s.strip()
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(t)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def tipo_evento_rua(title: str, slug: str) -> bool:
    t = (title or "").lower()
    s = (slug or "").lower()
    if ("bitcoin" in t and "5 minutos" in t) or "bitcoin-5-minutos" in s:
        return False
    if ("rodovia" in t and "5 minutos" in t and "carros" in t) or (
        "rodovia" in s and "5-minutos" in s and "carros" in s
    ):
        return False
    if (
        ("rua" in t and ("4m 40" in t or "4 minutos e 40" in t or "4 minutos" in t or "280" in t or "4m" in t))
        or "rua-4m-40" in s
        or "rua-4m" in s
        or (s.startswith("rua-") and "4m" in s)
    ):
        return True
    return False


def limiar_mais_de_ate(market: dict[str, Any]) -> Optional[int]:
    """Extrai N de «Mais de N» / «Até N» nas seleções (limiar da rodada)."""
    meta = market.get("metadata") or {}
    if isinstance(meta, dict):
        for key in ("valueNeeded", "threshold"):
            v = meta.get(key)
            if isinstance(v, (int, float)):
                return int(v)
    for sel in market.get("selections") or []:
        if not isinstance(sel, dict):
            continue
        label = (sel.get("label") or "") or ""
        code = (sel.get("code") or "") or ""
        m = re.search(r"mais\s+de\s+(\d+)", label, re.I)
        if m:
            try:
                return int(m.group(1)) + 1
            except ValueError:
                pass
        m = re.search(r"at[eé]\s+(\d+)", label, re.I)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
        m = re.search(r"_MAIS_DE_(\d+)", code, re.I)
        if m:
            try:
                return int(m.group(1)) + 1
            except ValueError:
                pass
        m = re.search(r"_ATE_(\d+)", code, re.I)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return None


def live_page_palpita_url(market_id: int, slug: str = "") -> str:
    """Página web com o vídeo WebRTC (OpenCV não abre o stream; use o browser)."""
    mid = int(market_id)
    s = (slug or "").strip()
    if s:
        return f"https://app.palpita.io/live/{mid}-market/{s}"
    return f"https://app.palpita.io/live/{mid}-market"


def stream_url_from_market(market: dict[str, Any], fallback: str) -> str:
    meta = market.get("metadata") or {}
    if isinstance(meta, dict):
        u = meta.get("streamUrl") or meta.get("stream_url")
        if isinstance(u, str) and u.strip().startswith("http"):
            return u.strip().rstrip("/") + "/"
    return fallback


def duracao_esperada_segundos(market: dict[str, Any]) -> Optional[int]:
    meta = market.get("metadata") or {}
    if isinstance(meta, dict):
        d = meta.get("marketDurationSeconds") or meta.get("market_duration_seconds")
        if isinstance(d, (int, float)) and d > 0:
            return int(d)
    return None


def fetch_market(market_id: int, timeout: float = 20.0) -> Optional[dict[str, Any]]:
    url = f"{public_api_base()}/markets/{int(market_id)}"
    try:
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=timeout)
        if r.status_code != 200:
            return None
        raw = r.json()
    except (requests.RequestException, ValueError):
        return None
    inner = unwrap_api_payload(raw)
    return inner if isinstance(inner, dict) else None


def list_open_markets_page(timeout: float = 20.0, limit: int = 80) -> list[dict[str, Any]]:
    url = f"{public_api_base()}/markets"
    try:
        r = requests.get(
            url,
            params={"status": "OPEN", "page": 1, "limit": limit},
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return []
        raw = r.json()
    except (requests.RequestException, ValueError):
        return []
    inner = unwrap_api_payload(raw)
    if not isinstance(inner, dict):
        return []
    items = inner.get("items")
    return items if isinstance(items, list) else []


def pick_latest_rua_market_id(items: list[dict[str, Any]]) -> Optional[int]:
    best_id: Optional[int] = None
    for m in items:
        if not isinstance(m, dict):
            continue
        if not tipo_evento_rua(str(m.get("title") or ""), str(m.get("slug") or "")):
            continue
        mid = m.get("id")
        try:
            mid_i = int(mid)
        except (TypeError, ValueError):
            continue
        if best_id is None or mid_i > best_id:
            best_id = mid_i
    return best_id


def janela_evento_segundos(market: dict[str, Any]) -> tuple[Optional[datetime], Optional[datetime], float]:
    """
    Devolve (abre, fecha, duração_nominal_seg).
    Duração nominal = fecha - abre, ou metadata.marketDurationSeconds, ou fallback 280.
    """
    from datetime import timedelta

    opens = parse_iso_datetime(market.get("opensAt"))
    closes = parse_iso_datetime(market.get("closesAt"))
    meta_d = duracao_esperada_segundos(market)

    if opens and closes:
        du = (closes - opens).total_seconds()
        if du > 0:
            return opens, closes, float(du)

    if closes and meta_d and opens is None:
        opens = closes - timedelta(seconds=meta_d)
        return opens, closes, float(meta_d)

    if opens and meta_d:
        closes = opens + timedelta(seconds=meta_d)
        return opens, closes, float(meta_d)

    fallback = float(meta_d or 280)
    return opens, closes, fallback


def labels_mais_ate_ui(market: dict[str, Any]) -> tuple[str, str]:
    """Textos «Mais de …» e «Até …» como no cartão Palpita (ordem por position)."""
    sels = [s for s in (market.get("selections") or []) if isinstance(s, dict)]
    sels.sort(key=lambda x: int(x.get("position") or 0))
    if len(sels) >= 2:
        a = str(sels[0].get("label") or "—").strip()
        b = str(sels[1].get("label") or "—").strip()
        return a, b
    return "—", "—"
