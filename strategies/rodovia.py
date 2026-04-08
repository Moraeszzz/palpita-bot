"""
strategies/rodovia.py — Estratégia para mercados de rodovia.

O rótulo da opção (ex.: «Mais de 80» vs «Até 80») define qual perna do binário
está sendo precificada; o histórico do bot usa slug:rótulo entre rodadas.

Lógica central (mean-reverting por padrão horário):
- Preço atual abaixo da média histórica do horário → contrato subvalorizado → BUY nesta opção
- Preço acima da média → não apostamos nesta opção (HOLD); a outra perna do binário tende a ser preferida
- Reforço em horário de pico; momentum confirma BUY

Base estatística: rodovias têm preços de mercado que gravitam em torno de valores
determinados pelo volume de tráfego no horário — esse padrão é estável e previsível,
tornando a reversão à média a estratégia mais eficaz.
"""

import numpy as np
from datetime import datetime, timezone

import database as db
from config import get_score_decisao_min
import learning_engine as le


PICOS = {
    "manha": (6, 9),
    "tarde": (17, 20),
}


def _is_pico(hora: int) -> bool:
    return any(inicio <= hora < fim for inicio, fim in PICOS.values())


async def analisar(
    local: str,
    market_id: int,
    selection_id: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    """
    Analisa mercado de rodovia usando estratégia mean-reverting.
    Returns (score, detalhes, decisao).
    """
    now = datetime.now(timezone.utc)
    dia_sem = now.weekday()
    hora = now.hour
    minuto = now.minute

    score, det, _ = await le.score_rodovia(
        local, dia_sem, hora, minuto, preco_atual, historico_recente, pesos
    )

    # Busca média histórica do horário atual
    faixa = le._faixa_hora(hora, minuto)
    feat = await db.get_feature("rodovia", local, dia_sem, faixa)
    media_hist = feat["media"] if feat else preco_atual
    det["media_hist"] = round(media_hist, 4)

    decisao = "HOLD"
    if score >= get_score_decisao_min() and media_hist > 0:
        diff_pct = (preco_atual - media_hist) / media_hist
        det["diff_pct_media"] = round(diff_pct, 4)

        if diff_pct < -0.03:
            decisao = "BUY"
            det["sinal"] = f"preco_abaixo_media ({diff_pct*100:.1f}%)"
        elif diff_pct > 0.03:
            decisao = "HOLD"
            det["sinal"] = f"preco_acima_media — sem aposta nesta opção ({diff_pct*100:.1f}%)"
            score = max(0.0, score - 18.0)

        # Reforço em horário de pico (só quando há candidatura a aposta)
        if decisao == "BUY" and _is_pico(hora):
            score = min(100.0, score + 8.0)
            det["bonus_pico"] = 8.0

        # Confirmação por momentum (3 velas consecutivas)
        if len(historico_recente) >= 3:
            ultimas = historico_recente[-3:]
            diffs = [ultimas[i + 1] - ultimas[i] for i in range(len(ultimas) - 1)]
            if decisao == "BUY" and all(d > 0 for d in diffs):
                score = min(100.0, score + 5.0)
                det["momentum"] = "alta_confirmada"

    det["is_pico"] = _is_pico(hora)
    det["estrategia"] = "rodovia_mean_reverting"
    det["score_final"] = round(score, 2)
    return round(score, 2), det, decisao
