"""
strategies/rua.py — Estratégia para mercados de rua/pedestres.

Lógica alinhada ao par complementar «Mais de» / «Até» no livro:
- Usa indicadores técnicos (streak, RSI, Z-score, etc.) via rua_technical_indicators
- Aplica regras de proteção para evitar "erros bestas"
- Preço desta perna acima da média histórica → BUY (maior score nesta perna)
- Preço abaixo da média → HOLD nesta opção (a outra perna tende a ser preferida)
- Anomalias fortes (±6%): reforço de score quando BUY
"""

import numpy as np
from datetime import datetime, timezone
from typing import Any, Optional

import database as db
from config import get_score_decisao_min
import learning_engine as le

# Importar indicadores técnicos
try:
    from rua_technical_indicators import (
        calcular_ajuste_indicadores_rua,
        _sinal_para_score,
    )
    INDICADORES_DISPONIVEIS = True
except ImportError:
    INDICADORES_DISPONIVEIS = False


def _zscore(valor: float, media: float, desvio: float) -> float:
    if desvio < 1e-9:
        return 0.0
    return (valor - media) / desvio


def _extrair_limiar_do_label(label: str) -> Optional[int]:
    """Extrai o número do label 'Mais de 82' ou 'Até 82'."""
    import re
    if not label:
        return None
    m = re.search(r"(\d+)", str(label))
    return int(m.group(1)) if m else None


async def analisar(
    local: str,
    market_id: int,
    selection_id: int,
    preco_atual: float,
    historico_recente: list[float],
    pesos: dict,
) -> tuple[float, dict, str]:
    """
    Analisa um mercado de rua com estratégia mean-reverting + indicadores técnicos.
    Returns (score, detalhes, decisao).
    """
    now = datetime.now(timezone.utc)
    dia_sem = now.weekday()
    hora = now.hour
    minuto = now.minute

    # Score base do learning engine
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

    # ═══════════════════════════════════════════════════════════════════
    # INTEGRAÇÃO COM INDICADORES TÉCNICOS
    # ═══════════════════════════════════════════════════════════════════
    indicadores_aplicados = False
    regra_protecao = None
    
    if INDICADORES_DISPONIVEIS:
        try:
            # Buscar histórico de resultados para calcular indicadores
            rows_palpita = await db.listar_palpita_resultados(tipo_evento="rua", limite=50)
            
            if len(rows_palpita) >= 5:
                # Extrair limiar do label (ex: "Mais de 82" → 82)
                limiar = _extrair_limiar_do_label(local) or 82
                
                # Calcular indicadores
                resultado_ind = calcular_ajuste_indicadores_rua(rows_palpita, limiar, limiar)
                
                if resultado_ind.get("ativo"):
                    indicadores_aplicados = True
                    delta_pm = resultado_ind.get("delta_pm", 0)
                    score_ind = resultado_ind.get("score_bruto", 0)
                    regra_protecao = resultado_ind.get("regra_protecao")
                    confianca_ind = resultado_ind.get("confianca", 0)
                    
                    # Adicionar detalhes ao output
                    det["indicadores_tecnicos"] = {
                        "delta_pm": delta_pm,
                        "score_bruto": score_ind,
                        "regra_protecao": regra_protecao,
                        "confianca": confianca_ind,
                    }
                    
                    # Adicionar indicadores principais
                    indicadores = resultado_ind.get("indicadores", {})
                    
                    streak = indicadores.get("streak", {})
                    if streak:
                        det["streak"] = {
                            "n": streak.get("streak", 0),
                            "direcao": streak.get("direcao"),
                            "reversao_esperada": streak.get("reversao_esperada", False),
                        }
                    
                    rsi = indicadores.get("rsi", {})
                    if rsi:
                        det["rsi"] = rsi.get("rsi", 50)
                    
                    zscore_ind = indicadores.get("zscore", {})
                    if zscore_ind:
                        det["zscore_indicador"] = zscore_ind.get("zscore", 0)
                    
                    consenso = indicadores.get("consenso", {})
                    if consenso:
                        det["consenso_indicadores"] = consenso.get("consenso", 0.5)
                    
                    # ═══════════════════════════════════════════════════════════════════
                    # APLICAR REGRA DE PROTEÇÃO (se houver)
                    # Regras de proteção têm prioridade sobre a análise normal
                    # ═══════════════════════════════════════════════════════════════════
                    if regra_protecao:
                        det["regra_protecao_ativa"] = regra_protecao
                        
                        # Ajustar score baseado na direção indicada
                        # score_ind > 0 = MAIS DE, score_ind < 0 = ATE
                        
                        # Verificar se esta seleção é "Mais de" ou "Até"
                        local_lower = local.lower()
                        eh_mais_de = "mais" in local_lower
                        eh_ate = "até" in local_lower or "ate" in local_lower
                        
                        if eh_mais_de and score_ind > 0:
                            # Indicadores sugerem MAIS DE e esta é a perna MAIS DE
                            score = min(100, score + 15 * abs(score_ind))
                            det["boost_indicadores"] = f"+{15 * abs(score_ind):.1f} (regra: {regra_protecao})"
                        elif eh_ate and score_ind < 0:
                            # Indicadores sugerem ATE e esta é a perna ATE
                            score = min(100, score + 15 * abs(score_ind))
                            det["boost_indicadores"] = f"+{15 * abs(score_ind):.1f} (regra: {regra_protecao})"
                        elif eh_mais_de and score_ind < 0:
                            # Indicadores sugerem ATE mas esta é a perna MAIS DE
                            score = max(0, score - 20 * abs(score_ind))
                            det["penalidade_indicadores"] = f"-{20 * abs(score_ind):.1f} (regra: {regra_protecao})"
                        elif eh_ate and score_ind > 0:
                            # Indicadores sugerem MAIS DE mas esta é a perna ATE
                            score = max(0, score - 20 * abs(score_ind))
                            det["penalidade_indicadores"] = f"-{20 * abs(score_ind):.1f} (regra: {regra_protecao})"
                    
                    else:
                        # Sem regra de proteção, aplicar ajuste normal
                        # delta_pm é um ajuste menor (-0.12 a +0.12)
                        ajuste_score = delta_pm * 50  # Converte para escala de score
                        
                        local_lower = local.lower()
                        eh_mais_de = "mais" in local_lower
                        
                        if eh_mais_de and delta_pm > 0:
                            score = min(100, score + ajuste_score)
                        elif not eh_mais_de and delta_pm < 0:
                            score = min(100, score + abs(ajuste_score))
                        elif eh_mais_de and delta_pm < 0:
                            score = max(0, score + ajuste_score)  # ajuste_score já é negativo
                        else:
                            score = max(0, score - abs(ajuste_score))
                        
                        if abs(ajuste_score) > 1:
                            det["ajuste_indicadores"] = round(ajuste_score, 2)
        
        except Exception as e:
            det["erro_indicadores"] = str(e)
    
    det["indicadores_aplicados"] = indicadores_aplicados

    # ═══════════════════════════════════════════════════════════════════
    # LÓGICA ORIGINAL DE MEAN-REVERTING
    # ═══════════════════════════════════════════════════════════════════
    decisao = "HOLD"
    if score >= get_score_decisao_min() and media_hist > 0:
        diff_pct = (preco_atual - media_hist) / media_hist
        det["diff_pct_media"] = round(diff_pct, 4)
        det["zscore_preco"] = round(_zscore(preco_atual, media_hist, desvio_hist), 3)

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
    
    # ═══════════════════════════════════════════════════════════════════
    # OVERRIDE: Se regra de proteção forte, forçar decisão
    # ═══════════════════════════════════════════════════════════════════
    if regra_protecao and "EXTREMO" in regra_protecao:
        # Regras extremas têm prioridade absoluta
        local_lower = local.lower()
        eh_mais_de = "mais" in local_lower
        
        # score_ind > 0 significa que indicadores sugerem MAIS DE
        score_ind = det.get("indicadores_tecnicos", {}).get("score_bruto", 0)
        
        if (eh_mais_de and score_ind > 0.5) or (not eh_mais_de and score_ind < -0.5):
            decisao = "BUY"
            score = max(score, 75)  # Score mínimo de 75 para regras extremas
            det["decisao_forcada"] = f"Regra {regra_protecao} ativa - BUY forçado"

    det["estrategia"] = "rua_mean_reverting_v2"
    det["score_final"] = round(score, 2)
    return round(score, 2), det, decisao
