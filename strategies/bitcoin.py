"""
strategies/bitcoin.py — Estratégia para mercados de Bitcoin/cripto.

Lógica central (detecção de regime + indicadores técnicos):
- Detecta regime de alta/baixa via EMA crossover confirmado por 3 ticks
- RSI filtra entradas em zonas extremas (overbought/oversold)
- Bandas de Bollinger identificam squeeze (baixa volatilidade → evitar)
- Score bônus quando EMA crossover e RSI confirmam a mesma direção

Base: mercados de cripto têm tendências persistentes de 2-4h (regimes).
Detectar e seguir o regime é mais eficaz que operar contra ele.
"""

import numpy as np
from datetime import datetime, timezone

import database as db
from config import get_score_decisao_min
import learning_engine as le


def _ema(values: list[float], period: int) -> float:
    if len(values) < period:
        return float(np.mean(values)) if values else 0.5
    arr = np.array(values[-period:], dtype=float)
    weights = np.exp(np.linspace(-1.0, 0.0, period))
    weights /= weights.sum()
    return float(np.dot(arr, weights))


def _rsi(values: list[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    arr = np.array(values[-(period+1):], dtype=float)
    diffs = np.diff(arr)
    gains = diffs[diffs > 0]
    losses = -diffs[diffs < 0]
    avg_gain = float(np.mean(gains)) if len(gains) > 0 else 1e-9
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 1e-9
    return 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))


def _bollinger(values: list[float], period: int = 20, std_mult: float = 2.0):
    arr = np.array(values[-period:], dtype=float) if len(values) >= period else np.array(values, dtype=float)
    mid = float(np.mean(arr))
    std = float(np.std(arr))
    return mid, mid + std_mult*std, mid - std_mult*std, (4*std)/(mid+1e-9)


def _lado_contrato_btc(local: str) -> str:
    """Identifica se a seleção é 'Sobe' ou 'Desce' pelo rótulo em local (slug:rótulo)."""
    part = (local.split(":", 1)[-1] if ":" in local else local or "").lower()
    if "sobe" in part or "up" in part or "alta" in part:
        return "sobe"
    if "desce" in part or "down" in part or "baixa" in part:
        return "desce"
    return ""


def _detect_regime(historico: list[float]) -> tuple[str, float]:
    """
    Detecta regime via EMA crossover confirmado por 3 ticks consecutivos.
    Retorna ('ALTA'|'BAIXA'|'LATERAL', confiança 0-1).
    """
    if len(historico) < 15:
        return "LATERAL", 0.0

    ema5_series  = [_ema(historico[max(0,i-15):i], 5)  for i in range(10, len(historico)+1)]
    ema10_series = [_ema(historico[max(0,i-15):i], 10) for i in range(10, len(historico)+1)]

    if len(ema5_series) < 3:
        return "LATERAL", 0.0

    alta_confirmada  = all(ema5_series[-k] > ema10_series[-k] for k in range(1, 4))
    baixa_confirmada = all(ema5_series[-k] < ema10_series[-k] for k in range(1, 4))

    # Confiança aumenta com mais ticks confirmados (até 10)
    if alta_confirmada:
        ticks = sum(1 for k in range(1, min(11, len(ema5_series)+1))
                    if ema5_series[-k] > ema10_series[-k])
        return "ALTA", min(1.0, ticks / 10.0)
    elif baixa_confirmada:
        ticks = sum(1 for k in range(1, min(11, len(ema5_series)+1))
                    if ema5_series[-k] < ema10_series[-k])
        return "BAIXA", min(1.0, ticks / 10.0)
    return "LATERAL", 0.0


async def analisar(
    local: str,
    market_id: int,
    selection_id: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    """
    Analisa mercado de bitcoin via detecção de regime + indicadores técnicos.
    Returns (score, detalhes, decisao).
    """
    now = datetime.now(timezone.utc)
    dia_sem = now.weekday()
    hora = now.hour
    minuto = now.minute

    score, det, _ = await le.score_bitcoin(
        local, dia_sem, hora, minuto, preco_atual, historico_recente, pesos
    )

    if len(historico_recente) < 15:
        det["estrategia"] = "bitcoin_regime"
        return round(score, 2), det, "HOLD"

    w_ind = pesos.get("indicadores_tecnicos", 1.0)

    # ── Detecção de regime ────────────────────────────────────────
    regime, conf_regime = _detect_regime(historico_recente)
    det["regime"] = regime
    det["conf_regime"] = round(conf_regime, 3)

    # ── RSI ──────────────────────────────────────────────────────
    rsi = _rsi(historico_recente, 14)
    det["rsi"] = round(rsi, 2)

    # ── Bollinger Bands ──────────────────────────────────────────
    mid, upper, lower, bw = _bollinger(historico_recente, 20)
    det["bb_bandwidth"] = round(bw, 4)

    decisao = "HOLD"
    lado = _lado_contrato_btc(local)
    det["lado_contrato"] = lado or "desconhecido"

    if score >= get_score_decisao_min():
        # Squeeze forte → não operar
        if bw < 0.01:
            score = max(0.0, score - 15 * w_ind)
            det["bb_estado"] = "squeeze"
        else:
            det["bb_estado"] = "normal"

            # Pernas Sobe/Desce complementares: mapeamento corrigido vs regime no livro.
            if regime == "ALTA" and rsi < 65 and lado == "desce":
                decisao = "BUY"
                score = min(100.0, score + 8 * w_ind * conf_regime)
                det["sinal"] = f"regime_alta → Desce (conf={conf_regime:.2f})"
            elif regime == "BAIXA" and rsi > 35 and lado == "sobe":
                decisao = "BUY"
                score = min(100.0, score + 8 * w_ind * conf_regime)
                det["sinal"] = f"regime_baixa → Sobe (conf={conf_regime:.2f})"

            if rsi < 25 and lado == "desce":
                decisao = "BUY"
                score = min(100.0, score + 12 * w_ind)
                det["rsi_sinal"] = "oversold_extremo_desce"
            elif rsi > 75 and lado == "sobe":
                decisao = "BUY"
                score = min(100.0, score + 12 * w_ind)
                det["rsi_sinal"] = "overbought_extremo_sobe"

    score = max(0.0, min(100.0, score))
    det["estrategia"] = "bitcoin_regime"
    det["score_final"] = round(score, 2)
    return round(score, 2), det, decisao
