"""
Metadados fixos por tipo de evento Palpita (pergunta + duração do ciclo).
Usados nos registros de abertura/fechamento no banco.
"""

from __future__ import annotations

TIPO_EVENTO_CATALOGO: dict[str, dict[str, str]] = {
    "bitcoin": {
        "pergunta": "Sobe ou desce?",
        "duracao": "5 minutos",
    },
    "rua": {
        "pergunta": "Quantas passagens?",
        "duracao": "4 minutos e 40 segundos",
    },
    "rodovia": {
        "pergunta": "Quantos carros?",
        "duracao": "5 minutos",
    },
}


def meta_tipo_evento(tipo: str) -> dict[str, str]:
    return TIPO_EVENTO_CATALOGO.get(
        tipo,
        {"pergunta": "Resultado do mercado", "duracao": "—"},
    )
