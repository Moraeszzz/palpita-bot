"""
strategies/__init__.py — Roteador de estratégias por tipo de evento.
"""

from strategies import rodovia, rua, bitcoin


async def analisar(
    tipo_evento: str,
    local: str,
    market_id: int,
    selection_id: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    """
    Despacha para a estratégia correta com base no tipo de evento.

    Returns:
        (score, detalhes, decisao)  onde decisao ∈ {'BUY','HOLD'}.
        BUY nesta perna (MAIS / ATÉ / Sobe / Desce, conforme o rótulo em `local`).
    """
    kwargs = dict(
        local=local,
        market_id=market_id,
        selection_id=selection_id,
        preco_atual=preco_atual,
        historico_recente=historico_recente,
        pesos=pesos,
    )
    if tipo_evento == "rodovia":
        return await rodovia.analisar(**kwargs)
    elif tipo_evento == "rua":
        return await rua.analisar(**kwargs)
    elif tipo_evento == "bitcoin":
        return await bitcoin.analisar(**kwargs)
    else:
        # Tipo desconhecido → usa estratégia genérica de rua
        return await rua.analisar(**kwargs)
