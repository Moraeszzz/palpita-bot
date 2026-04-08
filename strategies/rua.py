"""
strategies/rua.py — Estratégia para mercados de rua/pedestres.

Lógica alinhada ao par complementar «Mais de» / «Até» no livro:
- Preço desta perna acima da média histórica → BUY (maior score nesta perna)
- Preço abaixo da média → HOLD nesta opção (a outra perna tende a ser preferida)
- Anomalias fortes (±6%): reforço de score quando BUY
"""

import numpy as np
from datetime import datetime, timezone

import database as db
from config import get_score_decisao_min
import learning_engine as le


def _zscore(valor: float, media: float, desvio: float) -> float:
    if desvio < 1e-9:
        return 0.0
    return (valor - media) / desvio


async def analisar(
    local: str,
    market_id: int,
    selection_id: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    """
    Analisa um mercado de rua com estratégia mean-reverting.
    Returns (score, detalhes, decisao).
    """
    now = datetime.now(timezone.utc)
    dia_sem = now.weekday()
    hora = now.hour
    minuto = now.minute

    score, det, _ = await le.score_rua(
        local, dia_sem, hora, minuto, preco_atual, historico_recente, pesos
    )

    # Penalidade: fins de semana têm padrão diferente
    if dia_sem >= 5:
        score *= 0.85
        det["penalidade_fds"] = True

    # Busca média histórica do horário
    faixa = le._faixa_hora(hora, minuto)
    feat = await db.get_feature("rua", local, dia_sem, faixa)
    media_hist = feat["media"] if feat else preco_atual
    desvio_hist = feat["desvio_padrao"] if feat else 0.0
    det["media_hist"] = round(media_hist, 4)

    decisao = "HOLD"
    if score >= get_score_decisao_min() and media_hist > 0:
        diff_pct = (preco_atual - media_hist) / media_hist
        det["diff_pct_media"] = round(diff_pct, 4)
        det["zscore"] = round(_zscore(preco_atual, media_hist, desvio_hist), 3)

        if diff_pct > 0.03:
            decisao = "BUY"
            det["sinal"] = f"acima_media ({diff_pct*100:.1f}%)"
            if diff_pct > 0.06:
                score = min(100.0, score + 8.0)
                det["anomalia"] = "forte_alta"
        elif diff_pct < -0.03:
            decisao = "HOLD"
            det["sinal"] = f"abaixo_media — sem aposta nesta opção ({diff_pct*100:.1f}%)"
            score = max(0.0, score - 18.0)
            if diff_pct < -0.06:
                det["anomalia"] = "contrato_barato"

    det["estrategia"] = "rua_mean_reverting"
    det["score_final"] = round(score, 2)
    return round(score, 2), det, decisao
