"""
signal_generator.py — Gerador de sinais de entrada para mercados Rua.

Este módulo centraliza a lógica de geração de sinais, aplicando:
1. Indicadores técnicos (streak, RSI, Z-score, etc.)
2. Regras de proteção (evitar "erros bestas")
3. Filtros de confiança

Uso:
    from signal_generator import gerar_sinal_rua
    
    sinal = await gerar_sinal_rua(market_id=30159)
    print(sinal)
    # {
    #     'sinal': 'MAIS DE 82',
    #     'confianca': 85,
    #     'regra_aplicada': 'STREAK_EXTREMO_5+',
    #     'motivo': 'Streak de 5 eventos ATE - reversão forçada',
    #     ...
    # }
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

import database as db
from rua_technical_indicators import (
    calcular_ajuste_indicadores_rua,
    _streak_desde_novo,
    _sinal_rsi_dict,
    _zscore_dict,
    _valor_numerico_rodada_row,
    _analise_alternancia,
    _consenso_indicadores,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES
# ═══════════════════════════════════════════════════════════════════════════════

# Confiança mínima para emitir sinal (0-100)
CONFIANCA_MINIMA = int(os.environ.get("SIGNAL_CONFIANCA_MINIMA", "40"))

# Histórico máximo a considerar
HISTORICO_LIMITE = int(os.environ.get("SIGNAL_HISTORICO_LIMITE", "80"))


# ═══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ═══════════════════════════════════════════════════════════════════════════════

def _extrair_limiar_do_label(label: str) -> Optional[int]:
    """Extrai o número do label 'Mais de 82' ou 'Até 82'."""
    import re
    if not label:
        return None
    m = re.search(r"(\d+)", str(label))
    return int(m.group(1)) if m else None


def _lado_do_sinal(score: float) -> str:
    """Converte score (-1 a 1) para lado."""
    if score > 0.15:
        return "MAIS_DE"
    elif score < -0.15:
        return "ATE"
    return "NEUTRO"


def _formatar_sinal(lado: str, limiar: int) -> str:
    """Formata o sinal para exibição."""
    if lado == "MAIS_DE":
        return f"MAIS DE {limiar}"
    elif lado == "ATE":
        return f"ATÉ {limiar}"
    return "NEUTRO - NÃO OPERAR"


# ═══════════════════════════════════════════════════════════════════════════════
# GERADOR DE SINAL PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

async def gerar_sinal_rua(
    *,
    market_id: Optional[int] = None,
    mais_de_lim: Optional[int] = None,
    ate_lim: Optional[int] = None,
    limite_historico: int = HISTORICO_LIMITE,
) -> dict[str, Any]:
    """
    Gera sinal de entrada para mercado Rua.
    
    Args:
        market_id: ID do mercado (opcional, para logging)
        mais_de_lim: Limiar "Mais de X" (se None, usa último do histórico)
        ate_lim: Limiar "Até X" (se None, usa último do histórico)
        limite_historico: Quantidade de eventos passados a analisar
    
    Returns:
        dict com:
        - sinal: "MAIS DE XX" | "ATÉ XX" | "NEUTRO - NÃO OPERAR"
        - confianca: 0-100
        - score: -1 a 1 (negativo = ATE, positivo = MAIS DE)
        - regra_aplicada: nome da regra de proteção (se houver)
        - motivo: explicação do sinal
        - indicadores: todos os indicadores calculados
        - timestamp: quando foi gerado
    """
    
    # Carregar histórico
    rows = await db.listar_palpita_resultados(tipo_evento="rua", limite=limite_historico)
    
    if len(rows) < 5:
        return {
            "sinal": "NEUTRO - NÃO OPERAR",
            "confianca": 0,
            "score": 0,
            "regra_aplicada": None,
            "motivo": f"Histórico insuficiente ({len(rows)} eventos, mínimo 5)",
            "indicadores": {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market_id": market_id,
        }
    
    # Determinar limiares
    if mais_de_lim is None or ate_lim is None:
        # Usar do último evento
        ultimo = rows[0]
        mais_de_lim = mais_de_lim or _extrair_limiar_do_label(ultimo.get("opcao_mais_de_label")) or 82
        ate_lim = ate_lim or _extrair_limiar_do_label(ultimo.get("opcao_ate_label")) or 82
    
    limiar = (mais_de_lim + ate_lim) // 2
    
    # Calcular indicadores técnicos
    resultado_indicadores = calcular_ajuste_indicadores_rua(rows, mais_de_lim, ate_lim)
    
    indicadores = resultado_indicadores.get("indicadores", {})
    score = resultado_indicadores.get("score_bruto", 0)
    regra = resultado_indicadores.get("regra_protecao")
    confianca_raw = resultado_indicadores.get("confianca", 0)
    
    # Converter confiança para escala 0-100
    confianca = int(min(100, max(0, confianca_raw * 100)))
    
    # Determinar lado e formatar sinal
    lado = _lado_do_sinal(score)
    sinal = _formatar_sinal(lado, limiar)
    
    # Gerar motivo explicativo
    motivo = _gerar_motivo(indicadores, regra, score, confianca)
    
    # Verificar confiança mínima
    if confianca < CONFIANCA_MINIMA and regra is None:
        sinal = "NEUTRO - NÃO OPERAR"
        motivo = f"Confiança baixa ({confianca}% < {CONFIANCA_MINIMA}% mínimo). " + motivo
    
    return {
        "sinal": sinal,
        "lado": lado,
        "limiar": limiar,
        "confianca": confianca,
        "score": round(score, 4),
        "regra_aplicada": regra,
        "motivo": motivo,
        "indicadores": indicadores,
        "delta_pm": resultado_indicadores.get("delta_pm", 0),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "market_id": market_id,
        "mais_de_lim": mais_de_lim,
        "ate_lim": ate_lim,
        "historico_analisado": len(rows),
    }


def _gerar_motivo(indicadores: dict, regra: Optional[str], score: float, confianca: int) -> str:
    """Gera explicação textual do sinal."""
    
    partes = []
    
    # Se há regra de proteção, ela é o motivo principal
    if regra:
        streak = indicadores.get("streak", {})
        zscore = indicadores.get("zscore", {})
        rsi = indicadores.get("rsi", {})
        
        if "STREAK" in regra:
            n = streak.get("streak", 0)
            dir = streak.get("direcao", "?")
            dir_texto = "MAIS DE" if dir == "mais_de" else "ATÉ"
            partes.append(f"🔥 STREAK DETECTADO: {n} eventos consecutivos {dir_texto} → reversão esperada")
        
        elif "ZSCORE" in regra:
            z = zscore.get("zscore", 0)
            partes.append(f"📊 OUTLIER DETECTADO: Z-score {z:.2f} → valor extremo, reversão esperada")
        
        elif "RSI" in regra:
            r = rsi.get("rsi", 50)
            if r > 70:
                partes.append(f"📈 RSI SOBRECOMPRADO: {r:.0f} → mercado exausto, queda esperada")
            else:
                partes.append(f"📉 RSI SOBREVENDIDO: {r:.0f} → mercado exausto, alta esperada")
        
        elif "BOLLINGER" in regra:
            partes.append("📊 BOLLINGER EXTREMO: preço no limite das bandas → reversão esperada")
    
    # Adicionar consenso
    consenso = indicadores.get("consenso", {})
    if consenso.get("consenso", 0) >= 0.75:
        n_ind = consenso.get("total_indicadores", 0)
        dir = consenso.get("direcao", "?")
        partes.append(f"✅ CONSENSO FORTE: {consenso.get('consenso', 0)*100:.0f}% dos {n_ind} indicadores apontam {dir}")
    
    # Adicionar alternância se relevante
    alt = indicadores.get("alternancia", {})
    if alt.get("padrao_detectado") == "alternante":
        taxa = alt.get("taxa_alternancia", 0)
        partes.append(f"🔄 Padrão alternante detectado ({taxa*100:.0f}% alternância)")
    
    # Resumo do score
    if not partes:
        if abs(score) > 0.5:
            partes.append(f"Score combinado forte: {score:.2f}")
        elif abs(score) > 0.25:
            partes.append(f"Score combinado moderado: {score:.2f}")
        else:
            partes.append(f"Score combinado fraco: {score:.2f}")
    
    partes.append(f"(Confiança: {confianca}%)")
    
    return " | ".join(partes)


# ═══════════════════════════════════════════════════════════════════════════════
# ANÁLISE RÁPIDA (sem async, para uso em scripts)
# ═══════════════════════════════════════════════════════════════════════════════

def analisar_historico_sync(historico: list[dict[str, Any]], limiar: int = 82) -> dict[str, Any]:
    """
    Versão síncrona para análise de histórico já carregado.
    Útil para backtests e análises offline.
    
    Args:
        historico: Lista de eventos (mais recente primeiro)
        limiar: Limiar de corte
    
    Returns:
        Mesmo formato que gerar_sinal_rua()
    """
    if len(historico) < 5:
        return {
            "sinal": "NEUTRO - NÃO OPERAR",
            "confianca": 0,
            "score": 0,
            "motivo": "Histórico insuficiente",
        }
    
    resultado = calcular_ajuste_indicadores_rua(historico, limiar, limiar)
    
    indicadores = resultado.get("indicadores", {})
    score = resultado.get("score_bruto", 0)
    regra = resultado.get("regra_protecao")
    confianca = int(min(100, max(0, resultado.get("confianca", 0) * 100)))
    
    lado = _lado_do_sinal(score)
    sinal = _formatar_sinal(lado, limiar)
    motivo = _gerar_motivo(indicadores, regra, score, confianca)
    
    return {
        "sinal": sinal,
        "lado": lado,
        "limiar": limiar,
        "confianca": confianca,
        "score": round(score, 4),
        "regra_aplicada": regra,
        "motivo": motivo,
        "indicadores": indicadores,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# BACKTEST DAS REGRAS DE PROTEÇÃO
# ═══════════════════════════════════════════════════════════════════════════════

async def backtest_sinais(
    limite: int = 200,
    tipo_evento: str = "rua",
) -> dict[str, Any]:
    """
    Executa backtest dos sinais gerados.
    
    Simula o que teria acontecido se usássemos os sinais nos eventos passados.
    
    Returns:
        dict com métricas de performance
    """
    rows = await db.listar_palpita_resultados(tipo_evento=tipo_evento, limite=limite)
    
    if len(rows) < 60:
        return {"erro": f"Dados insuficientes ({len(rows)} eventos, mínimo 60)"}
    
    resultados = []
    acertos_por_regra = {}
    erros_por_regra = {}
    
    # Iterar do mais antigo para o mais recente
    # Para cada evento, usar os N anteriores para prever
    for i in range(50, len(rows)):
        # Histórico disponível no momento da previsão (mais recentes primeiro)
        historico_disponivel = rows[i-50:i][::-1]  # Reverter para mais recente primeiro
        
        # Evento que queremos prever
        evento_alvo = rows[i]
        
        # Extrair limiar
        limiar = _extrair_limiar_do_label(evento_alvo.get("opcao_mais_de_label")) or 82
        
        # Gerar sinal
        sinal_info = analisar_historico_sync(historico_disponivel, limiar)
        
        # Verificar resultado real
        resultado_label = (evento_alvo.get("resultado_label") or "").lower()
        if "mais" in resultado_label:
            resultado_real = "MAIS_DE"
        elif "até" in resultado_label or "ate" in resultado_label:
            resultado_real = "ATE"
        else:
            continue  # Pular eventos sem resultado claro
        
        # Verificar se acertou
        lado_previsto = sinal_info.get("lado", "NEUTRO")
        
        if lado_previsto == "NEUTRO":
            continue  # Não contabilizar neutros
        
        acertou = lado_previsto == resultado_real
        regra = sinal_info.get("regra_aplicada") or "COMBINADO"
        
        resultados.append({
            "market_id": evento_alvo.get("market_id"),
            "previsto": lado_previsto,
            "real": resultado_real,
            "acertou": acertou,
            "confianca": sinal_info.get("confianca", 0),
            "regra": regra,
        })
        
        # Contabilizar por regra
        if acertou:
            acertos_por_regra[regra] = acertos_por_regra.get(regra, 0) + 1
        else:
            erros_por_regra[regra] = erros_por_regra.get(regra, 0) + 1
    
    if not resultados:
        return {"erro": "Nenhum sinal gerado no backtest"}
    
    # Calcular métricas
    total = len(resultados)
    acertos = sum(1 for r in resultados if r["acertou"])
    taxa_acerto = acertos / total * 100
    
    # Métricas por regra
    metricas_regras = {}
    todas_regras = set(acertos_por_regra.keys()) | set(erros_por_regra.keys())
    for regra in todas_regras:
        ac = acertos_por_regra.get(regra, 0)
        er = erros_por_regra.get(regra, 0)
        tot = ac + er
        metricas_regras[regra] = {
            "acertos": ac,
            "erros": er,
            "total": tot,
            "taxa_acerto": round(ac / tot * 100, 2) if tot > 0 else 0,
        }
    
    # Métricas por faixa de confiança
    faixas = {
        "0-30": [r for r in resultados if r["confianca"] < 30],
        "30-50": [r for r in resultados if 30 <= r["confianca"] < 50],
        "50-70": [r for r in resultados if 50 <= r["confianca"] < 70],
        "70-100": [r for r in resultados if r["confianca"] >= 70],
    }
    metricas_confianca = {}
    for faixa, lista in faixas.items():
        if lista:
            ac = sum(1 for r in lista if r["acertou"])
            metricas_confianca[faixa] = {
                "total": len(lista),
                "acertos": ac,
                "taxa_acerto": round(ac / len(lista) * 100, 2),
            }
    
    return {
        "ok": True,
        "total_sinais": total,
        "acertos": acertos,
        "erros": total - acertos,
        "taxa_acerto_geral": round(taxa_acerto, 2),
        "metricas_por_regra": metricas_regras,
        "metricas_por_confianca": metricas_confianca,
        "amostra_resultados": resultados[-10:],  # Últimos 10 para debug
    }


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITÁRIO: LOG DE SINAL
# ═══════════════════════════════════════════════════════════════════════════════

def log_sinal(sinal: dict[str, Any], nivel: str = "INFO") -> None:
    """Loga o sinal de forma estruturada."""
    
    msg = (
        f"📊 SINAL GERADO | {sinal.get('sinal')} | "
        f"Confiança: {sinal.get('confianca')}% | "
        f"Regra: {sinal.get('regra_aplicada') or 'combinado'} | "
        f"Score: {sinal.get('score', 0):.3f}"
    )
    
    if nivel == "DEBUG":
        logger.debug(msg)
    elif nivel == "WARNING":
        logger.warning(msg)
    else:
        logger.info(msg)
    
    # Log detalhado dos indicadores em DEBUG
    if logger.isEnabledFor(logging.DEBUG):
        indicadores = sinal.get("indicadores", {})
        streak = indicadores.get("streak", {})
        if streak:
            logger.debug(
                f"  Streak: {streak.get('streak')}x {streak.get('direcao')} | "
                f"Prob reversão: {streak.get('prob_reversao', 0)*100:.0f}%"
            )
        rsi = indicadores.get("rsi", {})
        if rsi:
            logger.debug(f"  RSI: {rsi.get('rsi', 50):.1f} | Sinal: {rsi.get('sinal')}")
        zscore = indicadores.get("zscore", {})
        if zscore:
            logger.debug(f"  Z-Score: {zscore.get('zscore', 0):.2f} | Outlier: {zscore.get('outlier')}")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI PARA TESTES
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    
    async def main():
        print("=" * 60)
        print("  GERADOR DE SINAIS - TESTE")
        print("=" * 60)
        
        if len(sys.argv) > 1 and sys.argv[1] == "backtest":
            print("\n🔄 Executando backtest...\n")
            resultado = await backtest_sinais(limite=300)
            
            if resultado.get("erro"):
                print(f"❌ Erro: {resultado['erro']}")
                return
            
            print(f"📊 RESULTADOS DO BACKTEST")
            print(f"   Total de sinais: {resultado['total_sinais']}")
            print(f"   Acertos: {resultado['acertos']}")
            print(f"   Erros: {resultado['erros']}")
            print(f"   Taxa de acerto: {resultado['taxa_acerto_geral']:.2f}%")
            
            print(f"\n📈 POR REGRA DE PROTEÇÃO:")
            for regra, metricas in resultado.get("metricas_por_regra", {}).items():
                print(f"   {regra}: {metricas['taxa_acerto']:.1f}% ({metricas['acertos']}/{metricas['total']})")
            
            print(f"\n📊 POR FAIXA DE CONFIANÇA:")
            for faixa, metricas in resultado.get("metricas_por_confianca", {}).items():
                print(f"   {faixa}%: {metricas['taxa_acerto']:.1f}% ({metricas['acertos']}/{metricas['total']})")
        
        else:
            print("\n🔍 Gerando sinal atual...\n")
            sinal = await gerar_sinal_rua()
            
            print(f"🎯 SINAL: {sinal['sinal']}")
            print(f"📊 Confiança: {sinal['confianca']}%")
            print(f"📈 Score: {sinal['score']:.4f}")
            print(f"🛡️ Regra: {sinal['regra_aplicada'] or 'Combinado'}")
            print(f"💬 Motivo: {sinal['motivo']}")
            print(f"\n📋 Limiar: {sinal['limiar']} | Histórico: {sinal['historico_analisado']} eventos")
            
            # Mostrar indicadores principais
            ind = sinal.get("indicadores", {})
            streak = ind.get("streak", {})
            if streak.get("streak", 0) > 0:
                print(f"\n🔥 Streak: {streak['streak']}x {streak.get('direcao')}")
            
            rsi = ind.get("rsi", {})
            if rsi:
                print(f"📈 RSI: {rsi.get('rsi', 50):.1f}")
    
    # Executar
    asyncio.run(main())
