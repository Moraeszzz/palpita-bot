"""
Contagem oficial do pipeline Oracore (mesmo servidor do WebRTC em streaming3.oracore.tech).

O player HTML não inclui o número (só vídeo + Start); o SFU expõe GET /count em JSON.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


def oracore_count_base_url(market: Optional[dict[str, Any]]) -> Optional[str]:
    """
    Base HTTPS do host Oracore (ex.: https://streaming3.oracore.tech).

    - `metadata.streamUrl` com oracore → deriva o host.
    - `ORACORE_COUNT_BASE` no ambiente: usado para mercados Rua quando a API omite streamUrl
      ou para forçar o endpoint (ver doc em .env.example).
    """
    env = (os.environ.get("ORACORE_COUNT_BASE") or "").strip().rstrip("/")
    meta = (
        market.get("metadata")
        if isinstance(market, dict) and isinstance(market.get("metadata"), dict)
        else {}
    )
    su = str(meta.get("streamUrl") or meta.get("stream_url") or "").strip()

    if env:
        if su and "oracore" in su.lower():
            return env
        if isinstance(market, dict):
            from palpita_api import tipo_evento_rua

            if tipo_evento_rua(str(market.get("title") or ""), str(market.get("slug") or "")):
                return env
        return None

    if not su or "oracore" not in su.lower():
        return None
    p = urlparse(su)
    if not p.scheme or not p.netloc:
        return None
    return f"{p.scheme}://{p.netloc}".rstrip("/")


def oracore_base_for_fallback(market: Optional[dict[str, Any]]) -> str:
    """Host Oracore para GET /health e HLS quando só existe o URL genérico do stream."""
    b = oracore_count_base_url(market)
    if b:
        return b
    env = (os.environ.get("ORACORE_COUNT_BASE") or "").strip().rstrip("/")
    if env:
        return env
    return "https://streaming3.oracore.tech"


def _parse_line_segment(obj: Any) -> Optional[tuple[int, int, int, int]]:
    if not isinstance(obj, dict):
        return None
    try:
        return (int(obj["x1"]), int(obj["y1"]), int(obj["x2"]), int(obj["y2"]))
    except (KeyError, TypeError, ValueError):
        return None


def fetch_oracore_health_snapshot(market: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """
    Um único GET {base}/health: HLS + resolução de referência + linhas de tripwire
    (Palpita: pessoas na linha «vermelha», veículos na «verde» — coordenadas do pipeline Oracore).
    """
    hls_env = (os.environ.get("ORACORE_HLS_URL") or "").strip()
    base = oracore_base_for_fallback(market)
    j: Optional[dict[str, Any]] = None
    try:
        r = requests.get(
            f"{base}/health",
            headers={"Accept": "application/json"},
            timeout=min(20.0, float(os.environ.get("ORACORE_COUNT_TIMEOUT_SEC", "12"))),
        )
        if r.status_code == 200:
            raw = r.json()
            j = raw if isinstance(raw, dict) else None
    except Exception:
        logger.debug("Oracore GET /health falhou", exc_info=True)

    if j is None:
        if hls_env.startswith("http"):
            return {
                "base": base,
                "hls_url": hls_env,
                "ref_w": 0,
                "ref_h": 0,
                "line_people": None,
                "line_cars": None,
            }
        return None

    out_w = int(j.get("out_w") or 0)
    out_h = int(j.get("out_h") or 0)
    lp = _parse_line_segment(j.get("line_people")) or _parse_line_segment(j.get("line"))
    lc = _parse_line_segment(j.get("line_cars"))
    raw_url = j.get("url")
    hls = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip().startswith("http") else None
    if hls_env.startswith("http"):
        hls = hls_env
    return {
        "base": base,
        "hls_url": hls,
        "ref_w": out_w,
        "ref_h": out_h,
        "line_people": lp,
        "line_cars": lc,
    }


def fetch_oracore_hls_url(market: Optional[dict[str, Any]] = None) -> Optional[str]:
    """
    URL m3u8 (OpenCV). Usa ``ORACORE_HLS_URL`` ou ``fetch_oracore_health_snapshot``.
    """
    snap = fetch_oracore_health_snapshot(market)
    if not snap:
        return None
    u = snap.get("hls_url")
    return u if isinstance(u, str) and u.startswith("http") else None


def fetch_oracore_official_count(market: Optional[dict[str, Any]]) -> Optional[int]:
    """
    GET {base}/count → {"success": true, "data": {"count": int, "count_people": ..., "count_cars": ...}}
    Prioriza o campo `count` (contador combinado / linha oficial do stream).
    """
    base = oracore_count_base_url(market)
    if not base:
        return None
    url = f"{base}/count"
    try:
        r = requests.get(
            url,
            headers={"Accept": "application/json"},
            timeout=min(20.0, float(os.environ.get("ORACORE_COUNT_TIMEOUT_SEC", "12"))),
        )
        if r.status_code != 200:
            logger.debug("Oracore GET %s → HTTP %s", url, r.status_code)
            return None
        j = r.json()
    except Exception:
        logger.debug("Oracore GET %s falhou", url, exc_info=True)
        return None

    if isinstance(j, dict) and j.get("success") and isinstance(j.get("data"), dict):
        d = j["data"]
        for key in ("count", "count_people", "count_cars"):
            v = d.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return int(v)
    if isinstance(j, dict):
        v = j.get("count")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
    return None
