"""
learning_engine.py — Features agregadas, score 0–100 e ajuste por grupo (tipo+local+dia+faixa horária).
Cada grupo acumula acertos/erros; o fator multiplicativo do score atualiza-se na BD (database.bump_learning_grupo_feedback).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

import database as db
from config import get_score_decisao_min

logger = logging.getLogger(__name__)


def _faixa_minutes() -> int:
    return max(1, min(60, int(os.environ.get("LEARNING_FAIXA_MIN", "10"))))


def _faixa_hora(hora: int, minuto: int) -> str:
    fm = _faixa_minutes()
    bloco = (minuto // fm) * fm
    return f"{hora:02d}:{bloco:02d}"


def _calcular_features(valores: list[float]) -> dict:
    if not valores:
        return {
            "media": 0.0,
            "desvio_padrao": 0.0,
            "freq_alta": 0.0,
            "freq_baixa": 0.0,
            "tendencia_media": 0.0,
            "volatilidade": 0.0,
            "total_amostras": 0,
            "confianca": 0.0,
        }

    arr = np.array(valores, dtype=float)
    media = float(np.mean(arr))
    desvio = float(np.std(arr)) if len(arr) > 1 else 0.0
    diffs = np.diff(arr)
    freq_alta = float(np.sum(diffs > 0) / len(diffs)) if len(diffs) > 0 else 0.5
    freq_baixa = float(np.sum(diffs < 0) / len(diffs)) if len(diffs) > 0 else 0.5
    if len(arr) >= 3:
        x = np.arange(len(arr), dtype=float)
        slope = float(np.polyfit(x, arr, 1)[0])
        tendencia = slope / (media + 1e-9)
    else:
        tendencia = 0.0
    volatilidade = desvio / (media + 1e-9)
    confianca = min(1.0, len(arr) / 30.0)
    return {
        "media": round(media, 6),
        "desvio_padrao": round(desvio, 6),
        "freq_alta": round(freq_alta, 4),
        "freq_baixa": round(freq_baixa, 4),
        "tendencia_media": round(tendencia, 6),
        "volatilidade": round(volatilidade, 4),
        "total_amostras": len(arr),
        "confianca": round(confianca, 4),
    }


async def atualizar_features_grupo(
    tipo_evento: str,
    local: str,
    dia_semana: int,
    hora: int,
    minuto: int,
) -> dict:
    faixa = _faixa_hora(hora, minuto)
    eventos = await db.buscar_eventos_grupo(
        tipo_evento, local, dia_semana, hora, _faixa_minutes(), minuto=minuto, limite=80
    )
    valores = [e["valor"] for e in eventos if e["valor"] is not None]
    features = _calcular_features(valores)
    await db.upsert_feature(
        tipo_evento=tipo_evento,
        local=local,
        dia_semana=dia_semana,
        faixa_hora=faixa,
        **features,
    )
    return features


async def calcular_score(
    tipo_evento: str,
    local: str,
    dia_semana: int,
    hora: int,
    minuto: int,
    valor_atual: float,
    tendencia_recente: float,
    pesos: dict[str, float] | None = None,
) -> tuple[float, dict]:
    if pesos is None:
        pesos = await db.get_pesos()

    faixa = _faixa_hora(hora, minuto)
    feat = await db.get_feature(tipo_evento, local, dia_semana, faixa)
    detalhes = {
        "tipo_evento": tipo_evento,
        "local": local,
        "dia_semana": dia_semana,
        "faixa_hora": faixa,
        "valor_atual": valor_atual,
        "tendencia_recente": tendencia_recente,
    }

    if not feat or feat["total_amostras"] < 5:
        detalhes["motivo"] = "historico_insuficiente"
        boost = min(22.0, abs(tendencia_recente) * 180.0)
        return round(32.0 + boost, 2), detalhes

    media = feat["media"]
    desvio = feat["desvio_padrao"]
    tendencia_hist = feat["tendencia_media"]
    confianca = feat["confianca"]
    score = 0.0

    w1 = pesos.get("padrao_historico_horario", 1.0)
    if desvio > 0 and abs(valor_atual - media) <= desvio:
        score += 25 * w1
        detalhes["padrao_historico"] = "alinhado"
    elif desvio > 0 and abs(valor_atual - media) <= 2 * desvio:
        score += 12 * w1
        detalhes["padrao_historico"] = "proximo"
    else:
        detalhes["padrao_historico"] = "distante"

    w2 = pesos.get("comportamento_recente", 1.0)
    if media > 0 and abs(valor_atual - media) / media <= 0.10:
        score += 15 * w2
        detalhes["media_esperada"] = "sim"
    else:
        detalhes["media_esperada"] = "nao"

    w3 = pesos.get("tendencia_historica", 1.0)
    if (tendencia_hist > 0 and tendencia_recente > 0) or (
        tendencia_hist < 0 and tendencia_recente < 0
    ):
        score += 20 * w3
        detalhes["tendencia_confirmada"] = "sim"
    else:
        detalhes["tendencia_confirmada"] = "nao"

    w4 = pesos.get("comportamento_recente", 1.0)
    if feat["freq_alta"] > 0.45 and tendencia_recente > 0:
        score += 20 * w4
        detalhes["freq_alta_confirmada"] = "sim"
    elif feat["freq_baixa"] > 0.45 and tendencia_recente < 0:
        score += 20 * w4
        detalhes["freq_alta_confirmada"] = "sim (reversal)"
    else:
        detalhes["freq_alta_confirmada"] = "nao"

    score *= 0.7 + 0.3 * confianca
    score = max(0.0, min(100.0, score))
    detalhes["score_final"] = round(score, 2)
    detalhes["confianca_historico"] = round(confianca, 4)
    return round(score, 2), detalhes


def _tendencia_recente(valores: list[float]) -> float:
    if len(valores) < 2:
        return 0.0
    arr = np.array(valores[-10:], dtype=float)
    if len(arr) < 2:
        return 0.0
    x = np.arange(len(arr), dtype=float)
    slope = float(np.polyfit(x, arr, 1)[0])
    media = float(np.mean(arr))
    return slope / (media + 1e-9)


def learning_grupo_key(tipo: str, local: str, dia_semana: int, hora: int, minuto: int) -> str:
    return f"{tipo}|{local}|{dia_semana}|{_faixa_hora(hora, minuto)}"


async def registrar_feedback_grupo(grupo_key: Optional[str], win: bool) -> None:
    await db.bump_learning_grupo_feedback(grupo_key, win)


async def _score_tipo(
    tipo: str,
    local: str,
    dia_semana: int,
    hora: int,
    minuto: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    trend = _tendencia_recente(historico_recente)
    score, det = await calcular_score(
        tipo, local, dia_semana, hora, minuto, preco_atual, trend, pesos
    )
    faixa = _faixa_hora(hora, minuto)
    gk = learning_grupo_key(tipo, local, dia_semana, hora, minuto)
    det["learning_grupo_key"] = gk
    mult = await db.get_learning_grupo_fator(gk)
    det["learning_grupo_mult"] = round(mult, 4)
    score = max(0.0, min(100.0, score * mult))
    det["score_pos_grupo"] = round(score, 2)

    lim = get_score_decisao_min()
    decisao = "HOLD"

    if tipo == "rodovia":
        det["estrategia"] = "rodovia_continuidade"
        if score >= lim:
            feat_atual = await db.get_feature("rodovia", local, dia_semana, faixa)
            media_hist = feat_atual["media"] if feat_atual else preco_atual
            if media_hist > 0:
                diff_pct = (preco_atual - media_hist) / media_hist
                if diff_pct < -0.03:
                    decisao = "BUY"
                elif diff_pct > 0.03:
                    decisao = "SELL"
    elif tipo == "rua":
        # Complementar «Mais de» / «Até»: p(uma)+p(outra)≈1 — favorecer BUY quando esta perna
        # está cara vs média horária (fluxo a ajustar para a perna correta no livro).
        det["estrategia"] = "rua_mean_reverting"
        feat = await db.get_feature("rua", local, dia_semana, faixa)
        if score >= lim and feat:
            media = feat["media"]
            if media > 0:
                diff_pct = (preco_atual - media) / media
                if diff_pct > 0.03:
                    decisao = "BUY"
                    det["sinal"] = f"acima_media ({diff_pct*100:.1f}%)"
                    if diff_pct > 0.06:
                        score = min(100.0, score + 8.0)
                        det["anomalia"] = "forte_alta"
                elif diff_pct < -0.03:
                    decisao = "SELL"
                    det["sinal"] = f"abaixo_media ({diff_pct*100:.1f}%)"
                    if diff_pct < -0.06:
                        score = min(100.0, score + 8.0)
                        det["anomalia"] = "forte_baixa"
        det["score_final"] = round(score, 2)
    else:
        det["estrategia"] = "bitcoin_bollinger_hist"
        if score >= lim and len(historico_recente) >= 5:
            arr = np.array(historico_recente[-20:], dtype=float)
            media_bb = float(np.mean(arr))
            std_bb = float(np.std(arr))
            upper = media_bb + 2 * std_bb
            lower = media_bb - 2 * std_bb
            bandwidth = (upper - lower) / (media_bb + 1e-9)
            det["bollinger_bandwidth"] = round(bandwidth, 4)
            w_ind = pesos.get("indicadores_tecnicos", 1.0)
            if bandwidth < 0.02:
                score -= 20 * w_ind
                det["lateralizacao"] = "detectada"
            else:
                # Sobe/Desce são complementares no livro; alinhado à estratégia em strategies/bitcoin.
                if preco_atual >= upper and trend < 0:
                    decisao = "BUY"
                    score = min(100, score + 10 * w_ind)
                    det["sinal_bb"] = "overbought_bb_buy"
                elif preco_atual <= lower and trend > 0:
                    decisao = "SELL"
                    score = min(100, score + 10 * w_ind)
                    det["sinal_bb"] = "oversold_bb_sell"
                elif trend < 0 and preco_atual > 0.45:
                    decisao = "BUY"
                elif trend > 0 and preco_atual < 0.55:
                    decisao = "SELL"
        score = max(0.0, min(100.0, score))
        det["score_final"] = round(score, 2)

    return score, det, decisao


async def score_rodovia(
    local: str,
    dia_semana: int,
    hora: int,
    minuto: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    return await _score_tipo(
        "rodovia", local, dia_semana, hora, minuto, preco_atual, historico_recente, pesos
    )


async def score_rua(
    local: str,
    dia_semana: int,
    hora: int,
    minuto: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    return await _score_tipo(
        "rua", local, dia_semana, hora, minuto, preco_atual, historico_recente, pesos
    )


async def score_bitcoin(
    local: str,
    dia_semana: int,
    hora: int,
    minuto: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    return await _score_tipo(
        "bitcoin", local, dia_semana, hora, minuto, preco_atual, historico_recente, pesos
    )


async def rebuild_all_features() -> int:
    import aiosqlite

    rebuilt = 0
    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(
            "SELECT DISTINCT tipo_evento, local, dia_semana, hora, minuto FROM historico_eventos"
        )
        rows = await cur.fetchall()

    for row in rows:
        await atualizar_features_grupo(
            row["tipo_evento"],
            row["local"],
            row["dia_semana"],
            row["hora"],
            row["minuto"],
        )
        rebuilt += 1

    logger.info("Features reconstruídas para %s grupos.", rebuilt)
    return rebuilt
