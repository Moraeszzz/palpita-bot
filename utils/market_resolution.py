"""
Extrai da resposta da API do mercado qual selection venceu (quando disponível).
Usado para preencher o histórico de acertos por tipo de evento.
"""

from typing import Any, Optional


def _coerce_selection_id(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


_KEYS_MERCADO_RAIZ = (
    "winningSelectionId",
    "winnerSelectionId",
    "resultSelectionId",
    "resolvedSelectionId",
    "winningSelectionID",
    "result_selection_id",
    "winning_selection_id",
    "winner_selection_id",
)

_KEYS_OBJETO_ANINHADO = _KEYS_MERCADO_RAIZ + ("selectionId", "selection_id")


def _winner_id_em_campos(obj: Optional[dict], keys: tuple[str, ...]) -> Optional[int]:
    if not obj or not isinstance(obj, dict):
        return None
    for key in keys:
        w = _coerce_selection_id(obj.get(key))
        if w is not None and w > 0:
            return w
    return None


def winning_selection_id_from_market(market: dict) -> Optional[int]:
    """Tenta obter o ID da perna vencedora em mercado RESOLVED."""
    if not market or not isinstance(market, dict):
        return None
    w = _winner_id_em_campos(market, _KEYS_MERCADO_RAIZ)
    if w is not None:
        return w
    nested = market.get("resolution")
    if isinstance(nested, dict):
        w = _winner_id_em_campos(nested, _KEYS_OBJETO_ANINHADO)
        if w is not None:
            return w
    outcome = market.get("outcome")
    if isinstance(outcome, dict):
        w = _winner_id_em_campos(outcome, _KEYS_OBJETO_ANINHADO)
        if w is not None:
            return w
    for s in market.get("selections") or []:
        if not isinstance(s, dict):
            continue
        if s.get("winner") or s.get("won"):
            sid = s.get("selectionId") or s.get("id")
            if sid is not None:
                try:
                    return int(sid)
                except (TypeError, ValueError):
                    continue
        st = (s.get("status") or s.get("state") or "").upper()
        if st in ("WON", "WINNER", "WINNING"):
            sid = s.get("selectionId") or s.get("id")
            if sid is not None:
                try:
                    return int(sid)
                except (TypeError, ValueError):
                    continue
    return None


def label_for_selection(market: dict, selection_id: int) -> str:
    for s in market.get("selections") or []:
        if not isinstance(s, dict):
            continue
        sid = s.get("selectionId") or s.get("id")
        if sid is not None and int(sid) == int(selection_id):
            return str(s.get("label") or s.get("name") or "").strip() or str(selection_id)
    return str(selection_id)


def acerto_predicao(
    resultado_financeiro: str,
    selection_escolhida_id: int,
    selection_vencedora_id: Optional[int],
) -> str:
    """
    CERTO = previsão alinhada ao resultado do evento (vencedor conhecido ou WIN financeiro).
    ERRADO = perna escolhida não foi a vencedora / LOSS.
    INDETERMINADO = mercado cancelado etc.
    """
    r = (resultado_financeiro or "").upper()
    if r == "CANCELLED":
        return "INDETERMINADO"
    if selection_vencedora_id is not None:
        return "CERTO" if int(selection_escolhida_id) == int(selection_vencedora_id) else "ERRADO"
    if r == "WIN":
        return "CERTO"
    if r == "LOSS":
        return "ERRADO"
    return "INDETERMINADO"
