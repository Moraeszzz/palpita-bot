"""
backtest.py — Simulação histórica usando os dados dos últimos 30 dias.
Otimizado: usa cache de features em memória para evitar timeout.
"""

import logging
from datetime import datetime
import aiosqlite
import numpy as np

import database as db
import learning_engine as le

logger = logging.getLogger(__name__)

SCORE_MINIMO = 65.0
VALOR_POR_OP = 10.0
MAX_OPS_POR_GRUPO = 300


async def _score_rapido(
    tipo, local, dia_sem, hora, minuto,
    preco_atual, historico, pesos, features_cache
):
    faixa = le._faixa_hora(hora, minuto)
    feat = features_cache.get(f"{tipo}:{local}:{dia_sem}:{faixa}")
    if not feat or feat["total_amostras"] < 5:
        return 30.0, "HOLD"

    media = feat["media"]
    desvio = feat["desvio_padrao"]
    tendencia_hist = feat["tendencia_media"]
    confianca = feat["confianca"]
    freq_alta = feat["freq_alta"]
    freq_baixa = feat["freq_baixa"]
    trend = le._tendencia_recente(historico)

    score = 0.0
    w1 = pesos.get("padrao_historico_horario", 1.0)
    if desvio > 0 and abs(preco_atual - media) <= desvio:
        score += 25 * w1
    elif desvio > 0 and abs(preco_atual - media) <= 2 * desvio:
        score += 12 * w1

    w2 = pesos.get("comportamento_recente", 1.0)
    if media > 0 and abs(preco_atual - media) / media <= 0.10:
        score += 15 * w2

    w3 = pesos.get("tendencia_historica", 1.0)
    if (tendencia_hist > 0 and trend > 0) or (tendencia_hist < 0 and trend < 0):
        score += 20 * w3

    w4 = pesos.get("comportamento_recente", 1.0)
    if freq_alta > 0.45 and trend > 0:
        score += 20 * w4
    elif freq_baixa > 0.45 and trend < 0:
        score += 20 * w4

    score *= (0.7 + 0.3 * confianca)
    score = max(0.0, min(100.0, score))

    score_threshold = 45 if tipo == "bitcoin" else SCORE_MINIMO
    if score < score_threshold:
        return round(score, 2), "HOLD"

    decisao = "HOLD"
    if tipo == "rodovia":
        if media > 0:
            diff_pct = (preco_atual - media) / media
            if diff_pct < -0.03:
                decisao = "BUY"
            elif diff_pct > 0.03:
                decisao = "HOLD"
    elif tipo == "rua":
        if media > 0:
            diff_pct = (preco_atual - media) / media
            if diff_pct < -0.03:
                decisao = "BUY"
                if diff_pct < -0.06:
                    score = min(100, score + 8)
            elif diff_pct > 0.03:
                decisao = "HOLD"
                if diff_pct > 0.06:
                    score = max(0.0, score - 10)
    elif tipo == "bitcoin":
        if len(historico) >= 15:
            # Detecção de regime via EMA 3-tick confirmado
            from strategies.bitcoin import _ema, _rsi as _rsi_fn
            ema5_vals  = [_ema(historico[max(0,j-15):j], 5)  for j in range(10, len(historico)+1)]
            ema10_vals = [_ema(historico[max(0,j-15):j], 10) for j in range(10, len(historico)+1)]
            rsi_atual  = _rsi_fn(historico, 14)
            w_ind = pesos.get("indicadores_tecnicos", 1.0)
            if len(ema5_vals) >= 3:
                alta_conf  = all(ema5_vals[-k] > ema10_vals[-k] for k in range(1,4))
                baixa_conf = all(ema5_vals[-k] < ema10_vals[-k] for k in range(1,4))
                arr = np.array(historico[-20:], dtype=float)
                bw = (4*float(np.std(arr))) / (float(np.mean(arr))+1e-9)
                if bw < 0.01:
                    score = max(0, score - 15*w_ind)  # squeeze forte
                elif alta_conf and rsi_atual < 65:
                    lab = (local.split(":", 1)[-1] if ":" in local else local or "").lower()
                    if "sobe" in lab or "up" in lab or "alta" in lab:
                        decisao = "BUY"
                        score = min(100, score + 5 * w_ind)
                elif baixa_conf and rsi_atual > 35:
                    lab = (local.split(":", 1)[-1] if ":" in local else local or "").lower()
                    if "desce" in lab or "down" in lab or "baixa" in lab:
                        decisao = "BUY"
                        score = min(100, score + 5 * w_ind)

    return round(score, 2), decisao


async def run_backtest(tipo_evento=None, score_minimo=SCORE_MINIMO, max_ops_total=3000):
    features_list = await db.listar_features(tipo_evento)
    features_cache = {f["grupo_key"]: f for f in features_list}

    if not features_cache:
        return {"erro": "Nenhuma feature calculada. Use /ligar para gerar histórico."}

    pesos = await db.get_pesos()

    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        where = "WHERE timestamp >= datetime('now', '-30 days')"
        if tipo_evento:
            where += f" AND tipo_evento = '{tipo_evento}'"
        cur = await conn.execute(f"""
            SELECT tipo_evento, local, timestamp, valor
            FROM historico_eventos {where}
            ORDER BY tipo_evento, local, timestamp ASC
        """)
        rows = await cur.fetchall()

    if not rows:
        return {"erro": "Nenhum dado histórico encontrado."}

    grupos = {}
    for r in rows:
        chave = f"{r['tipo_evento']}:{r['local']}"
        grupos.setdefault(chave, []).append(
            (r["timestamp"], float(r["valor"]), r["tipo_evento"], r["local"])
        )

    wins = losses = 0
    lucro_total = 0.0
    lucros_acum = []
    sample_ops = []
    total_sim = 0

    for chave, eventos in grupos.items():
        if total_sim >= max_ops_total:
            break
        tipo, local = chave.split(":", 1)
        janela = []
        for idx, (ts_str, preco, _, _) in enumerate(eventos[:-1]):
            janela.append(preco)
            if len(janela) > 20:
                janela = janela[-20:]
            min_janela = 15 if tipo == "bitcoin" else 5
            if len(janela) < min_janela:
                continue
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            except Exception:
                continue

            score, decisao = await _score_rapido(
                tipo, local, ts.weekday(), ts.hour, ts.minute,
                preco, janela, pesos, features_cache
            )
            if score < score_minimo or decisao == "HOLD":
                continue

            preco_saida = eventos[idx + 1][1]
            lucro_pct = (preco_saida - preco) / (preco + 1e-9)
            lucro_brl = VALOR_POR_OP * lucro_pct
            resultado = "WIN" if lucro_pct > 0 else "LOSS"

            wins += resultado == "WIN"
            losses += resultado == "LOSS"
            lucro_total += lucro_brl
            lucros_acum.append(lucro_total)
            total_sim += 1

            if len(sample_ops) < 10:
                sample_ops.append({
                    "tipo": tipo, "decisao": decisao, "score": score,
                    "preco_entrada": round(preco, 4), "preco_saida": round(preco_saida, 4),
                    "lucro": round(lucro_brl, 4), "resultado": resultado,
                })

            if total_sim >= max_ops_total:
                break

    total = wins + losses
    if total == 0:
        return {
            "total_operacoes": 0, "wins": 0, "losses": 0,
            "taxa_acerto": 0.0, "lucro_total": 0.0,
            "drawdown_maximo": 0.0, "score_minimo_usado": score_minimo,
            "mensagem": "Score mínimo alto demais ou dados insuficientes (min 5 amostras/grupo).",
        }

    taxa = wins / total * 100
    arr = np.array(lucros_acum) if lucros_acum else np.array([0.0])
    max_dd = float(np.max(np.maximum.accumulate(arr) - arr))

    return {
        "total_operacoes": total,
        "wins": wins, "losses": losses,
        "taxa_acerto": round(taxa, 2),
        "lucro_total": round(lucro_total, 4),
        "drawdown_maximo": round(max_dd, 4),
        "lucro_medio_por_op": round(lucro_total / total, 6),
        "score_minimo_usado": score_minimo,
        "sample_ops": sample_ops,
        "truncado": total_sim >= max_ops_total,
    }
