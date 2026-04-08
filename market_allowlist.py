"""
Mercados cujos dados são coletados e processados pelo bot (Previsao.io / Palpita).

Padrão: Rodovia 27492, Bitcoin 27493, Rua 27494 — mesmos IDs das URLs app.palpita.io/live/...-market/...
Override: variável de ambiente ALLOWED_MARKET_IDS (vírgula), ex.: 27492,27493,27494

MARKET_ID_EVENT_TYPES (opcional): mapeia ID → tipo quando o título não traz palavras-chave.
Formato: 27492:rodovia,27493:bitcoin,27494:rua

BLOCKED_MARKET_IDS (opcional): IDs nunca usados no hub (escolha do mercado «mais recente» por tipo),
coletor, motor e simulação — mesmo que ainda apareçam na API Palpita. Ex.: 29290,12345
"""

from __future__ import annotations

import os
from functools import lru_cache

# IDs extraídos de https://app.palpita.io/live/27492-market/... etc.
_DEFAULT = "27492,27493,27494"
_DEFAULT_EVENT_TYPES = "27492:rodovia,27493:bitcoin,27494:rua"


@lru_cache(maxsize=1)
def get_market_id_event_types() -> dict[int, str]:
    raw = os.environ.get("MARKET_ID_EVENT_TYPES", _DEFAULT_EVENT_TYPES).strip()
    out: dict[int, str] = {}
    if not raw:
        return out
    for part in raw.split(","):
        part = part.strip()
        if ":" not in part:
            continue
        mid_s, tipo = part.split(":", 1)
        mid_s, tipo = mid_s.strip(), tipo.strip().lower()
        if tipo not in ("rodovia", "rua", "bitcoin"):
            continue
        try:
            out[int(mid_s)] = tipo
        except ValueError:
            continue
    return out


def event_type_for_market_id(market_id: int | None) -> str | None:
    if market_id is None:
        return None
    return get_market_id_event_types().get(int(market_id))


@lru_cache(maxsize=1)
def get_allowed_market_ids() -> frozenset[int]:
    raw = os.environ.get("ALLOWED_MARKET_IDS", _DEFAULT).strip()
    if not raw:
        return frozenset()
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            continue
    return frozenset(out)


@lru_cache(maxsize=1)
def get_blocked_market_ids() -> frozenset[int]:
    raw = os.environ.get("BLOCKED_MARKET_IDS", "").strip()
    if not raw:
        return frozenset()
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            continue
    return frozenset(out)


def is_market_blocked(market_id: int) -> bool:
    return int(market_id) in get_blocked_market_ids()


def is_market_allowed(market_id: int) -> bool:
    if is_market_blocked(market_id):
        return False
    allowed = get_allowed_market_ids()
    if not allowed:
        return False
    return int(market_id) in allowed


def reload_allowlist() -> None:
    get_allowed_market_ids.cache_clear()
    get_market_id_event_types.cache_clear()
    get_blocked_market_ids.cache_clear()
