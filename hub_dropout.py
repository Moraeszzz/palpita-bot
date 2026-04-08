"""
Drop automático de confiança no modelo quando o histórico de acertos do hub
(CERTO/ERRADO) mostra taxa de erro alta nas últimas N previsões.

- Rua (IA + blend): reduz o peso do modelo local (histórico) vs. IA.
- Rodovia / Bitcoin (só estatístico): encolhe a probabilidade para ~50/50 (menos convicção).
"""

from __future__ import annotations

import os
from typing import Any


def avaliar_dropout_hub(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    `rows`: últimas previsões resolvidas (campo `acerto_analise` em CERTO/ERRADO).
    Se há pelo menos HUB_DROPOUT_MIN_TRADES e taxa de erro > HUB_DROPOUT_ERRO_LIMIAR,
    marca dropout_ativo e define fator multiplicador do peso / convicção.
    """
    # Valores mais baixos reagem mais cedo a sequências de erro (antes 50 exigia muita história).
    min_n = max(1, int(os.environ.get("HUB_DROPOUT_MIN_TRADES", "24")))
    limiar = float(os.environ.get("HUB_DROPOUT_ERRO_LIMIAR", "0.45"))
    mult = max(0.0, min(1.0, float(os.environ.get("HUB_DROPOUT_PESO_MULT", "0.55"))))

    n = len(rows)
    out: dict[str, Any] = {
        "dropout_ativo": False,
        "n_amostras_hub": n,
        "min_trades_requerido": min_n,
        "taxa_erro": None,
        "erros": None,
        "limiar_erro": limiar,
        "fator_peso_modelo": 1.0,
        "motivo": "amostras_insuficientes" if n < min_n else "taxa_erro_ok",
    }
    if n < min_n:
        return out
    erros = sum(1 for r in rows if (r or {}).get("acerto_analise") == "ERRADO")
    taxa_erro = erros / float(n)
    out["erros"] = erros
    out["taxa_erro"] = round(taxa_erro, 4)
    if taxa_erro > limiar:
        out["dropout_ativo"] = True
        out["fator_peso_modelo"] = mult
        out["motivo"] = f"taxa_erro>{limiar}"
    return out


def ajustar_peso_blend_modelo_local(
    w_base: float,
    rows_hub: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """
    Reduz o peso do modelo local no blend Rua quando `avaliar_dropout_hub` dispara.
    """
    meta = avaliar_dropout_hub(rows_hub)
    w_min = max(0.0, min(0.5, float(os.environ.get("HUB_DROPOUT_PESO_MIN", "0.12"))))
    w_adj = float(w_base)
    if meta.get("dropout_ativo"):
        f = float(meta.get("fator_peso_modelo") or 1.0)
        w_adj = max(w_min, w_base * f)
    meta["peso_modelo_local_antes"] = round(w_base, 4)
    meta["peso_modelo_local_depois"] = round(w_adj, 4)
    return w_adj, meta


def encolher_probabilidade_dropout(base: float, dropout_meta: dict[str, Any]) -> float:
    """Encolhe desvio face a 0,5 quando dropout ativo (Rodovia / Bitcoin)."""
    if not dropout_meta.get("dropout_ativo"):
        return max(0.0, min(1.0, float(base)))
    k = max(0.0, min(1.0, float(os.environ.get("HUB_DROPOUT_CONVICTION_MULT", "0.55"))))
    b = max(0.0, min(1.0, float(base)))
    return max(0.0, min(1.0, 0.5 + (b - 0.5) * k))
