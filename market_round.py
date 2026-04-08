"""
Rodadas recorrentes (mesmo market_id, novo opensAt): janela de apostas e chave de rodada.

Regras Palpita (ex. Rodovia 5 min): apostas só até closesBettingAt (~2m30 após a abertura).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional


def parse_api_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def round_opens_key(market: dict[str, Any]) -> Optional[str]:
    """Identifica a rodada atual; muda a cada novo ciclo do mesmo mercado."""
    for k in ("opensAt", "createdAt", "openAt"):
        v = market.get(k)
        if v:
            return str(v).strip()
    return None


def betting_deadline_utc(market: dict[str, Any]) -> Optional[datetime]:
    """Momento em UTC após o qual não se aceita mais aposta nesta rodada."""
    d = parse_api_datetime(market.get("closesBettingAt"))
    if d is not None:
        return d.astimezone(timezone.utc)
    op = parse_api_datetime(market.get("opensAt") or market.get("createdAt"))
    if op is not None:
        return (op + timedelta(seconds=150)).astimezone(timezone.utc)
    return None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def pode_apostar_nesta_rodada(market: dict[str, Any], agora_utc: Optional[datetime] = None) -> bool:
    """True se ainda estamos dentro da janela de apostas da rodada."""
    agora = agora_utc or utc_now()
    deadline = betting_deadline_utc(market)
    if deadline is None:
        return True
    return agora < deadline
