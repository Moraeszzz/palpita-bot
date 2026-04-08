"""
smart_signal_generator.py — Gerador de Sinais Inteligente

Sistema simplificado que:
1. Usa o motor de aprendizado inteligente
2. Gera sinais claros com explicações
3. Rastreia performance em tempo real
4. Ajusta automaticamente com base em resultados

Uso:
    from smart_signal_generator import gerar_sinal, registrar_feedback
    
    # Gerar sinal
    sinal = await gerar_sinal("rua", limiar=82)
    print(sinal)  # {"sinal": "MAIS DE 82", "confianca": 75, ...}
    
    # Após resultado, registrar feedback
    await registrar_feedback(sinal["id"], "MAIS_DE")  # resultado real
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import database as db
from intelligent_learning_engine import (
    get_engine,
    IntelligentLearningEngine,
    Prediction,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES
# ══════════════════════════════════════════════════════════════════════════════

CONFIANCA_MINIMA = int(os.environ.get("SIGNAL_CONFIANCA_MIN", "35"))
CACHE_TTL_SECONDS = int(os.environ.get("SIGNAL_CACHE_TTL", "60"))


# ══════════════════════════════════════════════════════════════════════════════
# CACHE DE SINAIS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CachedSignal:
    """Sinal em cache."""
    id: str
    tipo_evento: str
    local: str
    limiar: Optional[int]
    prediction: Prediction
    created_at: datetime
    resultado_real: Optional[str] = None
    feedback_at: Optional[datetime] = None


_signal_cache: Dict[str, CachedSignal] = {}
_signal_por_market_id: Dict[int, str] = {}


def _limpar_cache_antigo():
    """Remove sinais antigos do cache."""
    global _signal_cache, _signal_por_market_id
    cutoff = datetime.now(timezone.utc) - timedelta(hours=2)
    _signal_cache = {
        k: v for k, v in _signal_cache.items()
        if v.created_at > cutoff
    }
    # Remove mapeamentos órfãos para market_id
    _signal_por_market_id = {
        mid: sid for mid, sid in _signal_por_market_id.items()
        if sid in _signal_cache
    }


# ══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES PRINCIPAIS
# ══════════════════════════════════════════════════════════════════════════════

async def gerar_sinal(
    tipo_evento: str,
    local: str = "",
    limiar: Optional[int] = None,
    market_id: Optional[int] = None,
    usar_cache: bool = True,
) -> Dict[str, Any]:
    """
    Gera um sinal de trading inteligente.
    
    Args:
        tipo_evento: "rua", "rodovia", "bitcoin"
        local: Nome do local (opcional)
        limiar: Limiar de decisão (ex: 82 para "Mais de 82")
        market_id: ID do mercado (para logging)
        usar_cache: Se deve usar cache
    
    Returns:
        Dict com sinal, confiança, motivo e detalhes
    """
    _limpar_cache_antigo()
    
    # Obter motor de aprendizado
    engine = await get_engine()
    
    # Carregar histórico recente
    historico = await _carregar_historico_recente(tipo_evento, limite=80)
    valores = _extrair_valores(historico)
    
    # Se não temos limiar, tentar extrair do histórico
    if limiar is None and historico:
        limiar = _extrair_limiar(historico[0])
    
    # Gerar previsão
    prediction = await engine.gerar_previsao(
        tipo_evento=tipo_evento,
        local=local,
        valores_recentes=valores,
        limiar=limiar,
    )
    
    # Criar ID único para rastreamento
    signal_id = str(uuid.uuid4())[:8]
    
    # Cachear para feedback posterior
    cached = CachedSignal(
        id=signal_id,
        tipo_evento=tipo_evento,
        local=local,
        limiar=limiar,
        prediction=prediction,
        created_at=datetime.now(timezone.utc),
    )
    _signal_cache[signal_id] = cached
    if market_id is not None:
        try:
            _signal_por_market_id[int(market_id)] = signal_id
        except (TypeError, ValueError):
            pass
    
    # Formatar resposta
    return _formatar_resposta(signal_id, prediction, tipo_evento, limiar, market_id)


def _formatar_resposta(
    signal_id: str,
    prediction: Prediction,
    tipo_evento: str,
    limiar: Optional[int],
    market_id: Optional[int],
) -> Dict[str, Any]:
    """Formata a resposta do sinal."""
    
    # Formatar sinal legível
    if prediction.sinal == "NEUTRO":
        sinal_texto = "NEUTRO - NÃO OPERAR"
    elif tipo_evento in ("rua", "rodovia"):
        if prediction.sinal == "MAIS_DE":
            sinal_texto = f"MAIS DE {limiar}" if limiar else "MAIS DE"
        else:
            sinal_texto = f"ATÉ {limiar}" if limiar else "ATÉ"
    else:  # bitcoin
        sinal_texto = "SOBE" if prediction.sinal == "SOBE" else "DESCE"
    
    # Calcular confiança percentual
    confianca_pct = int(prediction.confianca * 100)
    
    # Verificar se confiança é suficiente
    if confianca_pct < CONFIANCA_MINIMA and prediction.sinal != "NEUTRO":
        sinal_texto = "NEUTRO - CONFIANÇA BAIXA"
        motivo = f"Confiança {confianca_pct}% < {CONFIANCA_MINIMA}% mínimo. {prediction.motivo}"
    else:
        motivo = prediction.motivo
    
    # Extrair indicadores principais
    indicadores_resumo = _resumir_indicadores(prediction.indicadores)
    
    return {
        "id": signal_id,
        "sinal": sinal_texto,
        "lado": prediction.sinal,
        "confianca": confianca_pct,
        "score": round(prediction.score, 4),
        "motivo": motivo,
        "indicadores": indicadores_resumo,
        "contexto": prediction.contexto,
        "limiar": limiar,
        "tipo_evento": tipo_evento,
        "market_id": market_id,
        "timestamp": prediction.timestamp.isoformat(),
        "pode_operar": confianca_pct >= CONFIANCA_MINIMA and prediction.sinal != "NEUTRO",
    }


def _resumir_indicadores(indicadores: Dict[str, Any]) -> Dict[str, Any]:
    """Cria resumo simplificado dos indicadores."""
    resumo = {}
    
    # Streak
    streak = indicadores.get("streak", {})
    if streak.get("detectado"):
        resumo["streak"] = {
            "tamanho": streak["tamanho"],
            "direcao": streak["direcao"],
            "prob_reversao": f"{streak.get('prob_reversao', 0.5)*100:.0f}%",
        }
    
    # RSI
    rsi = indicadores.get("rsi", {})
    if rsi:
        resumo["rsi"] = {
            "valor": round(rsi.get("valor", 50), 1),
            "status": (
                "sobrecomprado" if rsi.get("sobrecomprado")
                else "sobrevendido" if rsi.get("sobrevendido")
                else "normal"
            ),
        }
    
    # Z-score
    zscore = indicadores.get("zscore", {})
    if zscore:
        resumo["zscore"] = {
            "valor": round(zscore.get("valor", 0), 2),
            "extremo": zscore.get("extremo", False),
        }
    
    # Distribuição
    dist = indicadores.get("distribuicao", {})
    if dist:
        resumo["distribuicao"] = {
            k: f"{v*100:.0f}%" for k, v in dist.items()
        }
    
    # Estatísticas
    stats = indicadores.get("estatisticas", {})
    if stats:
        resumo["estatisticas"] = {
            "media": round(stats.get("media", 0), 1),
            "tendencia": "alta" if stats.get("tendencia", 0) > 0 else "baixa" if stats.get("tendencia", 0) < 0 else "neutra",
        }
    
    return resumo


async def registrar_feedback(signal_id: str, resultado_real: str) -> Dict[str, Any]:
    """
    Registra o resultado real de um sinal, permitindo aprendizado.
    
    Args:
        signal_id: ID do sinal gerado anteriormente
        resultado_real: "MAIS_DE", "ATE", "SOBE", "DESCE"
    
    Returns:
        Dict com resultado do feedback
    """
    if signal_id not in _signal_cache:
        return {
            "ok": False,
            "erro": f"Sinal {signal_id} não encontrado no cache",
        }
    
    cached = _signal_cache[signal_id]
    
    if cached.resultado_real is not None:
        return {
            "ok": False,
            "erro": "Feedback já registrado para este sinal",
        }
    
    # Obter motor de aprendizado
    engine = await get_engine()
    
    # Registrar resultado
    await engine.registrar_resultado(
        tipo_evento=cached.tipo_evento,
        local=cached.local,
        previsao=cached.prediction,
        resultado_real=resultado_real,
    )
    
    # Atualizar cache
    cached.resultado_real = resultado_real
    cached.feedback_at = datetime.now(timezone.utc)
    
    acertou = cached.prediction.sinal == resultado_real
    
    return {
        "ok": True,
        "signal_id": signal_id,
        "previsto": cached.prediction.sinal,
        "real": resultado_real,
        "acertou": acertou,
        "mensagem": f"{'✓ ACERTO' if acertou else '✗ ERRO'}: Previsto {cached.prediction.sinal}, Real {resultado_real}",
    }


def _resultado_real_from_label(tipo_evento: str, label: Optional[str]) -> Optional[str]:
    s = (label or "").strip().lower()
    if not s:
        return None
    if tipo_evento in ("rua", "rodovia"):
        if "mais" in s:
            return "MAIS_DE"
        if "até" in s or "ate" in s:
            return "ATE"
        return None
    if tipo_evento == "bitcoin":
        if "sobe" in s or "alta" in s:
            return "SOBE"
        if "desce" in s or "baixa" in s:
            return "DESCE"
    return None


def _extrair_limiar_de_labels(
    opcao_mais_de_label: Optional[str],
    opcao_ate_label: Optional[str],
) -> Optional[int]:
    import re
    txt = str(opcao_mais_de_label or opcao_ate_label or "")
    m = re.search(r"(\d+)", txt)
    return int(m.group(1)) if m else None


async def gerar_sinal_automatico_mercado(
    *,
    tipo_evento: str,
    market_id: int,
    local: str = "",
    opcao_mais_de_label: Optional[str] = None,
    opcao_ate_label: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Gera sinal automaticamente para um mercado OPEN e guarda mapeamento por market_id.
    Se já houver sinal para este market_id em cache, devolve-o sem duplicar geração.
    """
    _limpar_cache_antigo()
    mid = int(market_id)
    sid = _signal_por_market_id.get(mid)
    if sid and sid in _signal_cache:
        c = _signal_cache[sid]
        return _formatar_resposta(sid, c.prediction, c.tipo_evento, c.limiar, mid)

    limiar = None
    if tipo_evento in ("rua", "rodovia"):
        limiar = _extrair_limiar_de_labels(opcao_mais_de_label, opcao_ate_label)
    return await gerar_sinal(
        tipo_evento=tipo_evento,
        local=local,
        limiar=limiar,
        market_id=mid,
        usar_cache=True,
    )


async def registrar_feedback_por_market_id(
    *,
    tipo_evento: str,
    market_id: int,
    resultado_label: Optional[str],
) -> Dict[str, Any]:
    """
    Registra feedback automático a partir do market_id resolvido.
    Usado pelo watcher quando a rodada fecha.
    """
    _limpar_cache_antigo()
    mid = int(market_id)
    sid = _signal_por_market_id.get(mid)
    if not sid:
        return {"ok": False, "erro": "sem_sinal_mapeado", "market_id": mid}
    resultado_real = _resultado_real_from_label(tipo_evento, resultado_label)
    if not resultado_real:
        return {"ok": False, "erro": "resultado_label_indefinido", "market_id": mid}
    res = await registrar_feedback(sid, resultado_real)
    res["market_id"] = mid
    return res


async def get_estatisticas(tipo_evento: str) -> Dict[str, Any]:
    """Retorna estatísticas de performance do sistema."""
    engine = await get_engine()
    stats = engine.get_estatisticas(tipo_evento)
    
    # Adicionar métricas do cache
    sinais_cache = [s for s in _signal_cache.values() if s.tipo_evento == tipo_evento]
    sinais_com_feedback = [s for s in sinais_cache if s.resultado_real is not None]
    
    if sinais_com_feedback:
        acertos = sum(1 for s in sinais_com_feedback if s.prediction.sinal == s.resultado_real)
        stats["sessao_atual"] = {
            "sinais_gerados": len(sinais_cache),
            "sinais_com_feedback": len(sinais_com_feedback),
            "acertos": acertos,
            "taxa_acerto": f"{acertos / len(sinais_com_feedback) * 100:.1f}%",
        }
    else:
        stats["sessao_atual"] = {
            "sinais_gerados": len(sinais_cache),
            "sinais_com_feedback": 0,
            "mensagem": "Nenhum feedback registrado ainda",
        }
    
    return stats


async def backtest(
    tipo_evento: str,
    limite: int = 200,
) -> Dict[str, Any]:
    """
    Executa backtest do sistema.
    
    Simula previsões nos dados históricos e calcula métricas.
    """
    historico = await _carregar_historico_recente(tipo_evento, limite=limite)
    
    if len(historico) < 60:
        return {
            "ok": False,
            "erro": f"Dados insuficientes ({len(historico)} eventos, mínimo 60)",
        }
    
    engine = await get_engine()
    resultados = []
    
    # Iterar do mais antigo para o mais recente
    # Para cada evento, usar os anteriores para prever
    for i in range(50, len(historico)):
        # Histórico disponível no momento
        hist_disponivel = historico[i-50:i]
        valores = _extrair_valores(hist_disponivel)
        
        # Evento alvo
        evento_alvo = historico[i]
        limiar = _extrair_limiar(evento_alvo)
        
        # Gerar previsão (sem usar o evento atual)
        prediction = await engine.gerar_previsao(
            tipo_evento=tipo_evento,
            local="",
            valores_recentes=valores,
            limiar=limiar,
        )
        
        # Extrair resultado real
        resultado_real = _extrair_resultado(evento_alvo, tipo_evento)
        if not resultado_real:
            continue
        
        # Verificar acerto
        acertou = prediction.sinal == resultado_real
        
        resultados.append({
            "market_id": evento_alvo.get("market_id"),
            "previsto": prediction.sinal,
            "real": resultado_real,
            "acertou": acertou,
            "confianca": int(prediction.confianca * 100),
            "score": round(prediction.score, 3),
        })
    
    if not resultados:
        return {
            "ok": False,
            "erro": "Nenhum resultado válido gerado",
        }
    
    # Calcular métricas
    total = len(resultados)
    acertos = sum(1 for r in resultados if r["acertou"])
    
    # Por faixa de confiança
    faixas = {
        "0-40": [r for r in resultados if r["confianca"] < 40],
        "40-60": [r for r in resultados if 40 <= r["confianca"] < 60],
        "60-80": [r for r in resultados if 60 <= r["confianca"] < 80],
        "80-100": [r for r in resultados if r["confianca"] >= 80],
    }
    
    metricas_faixas = {}
    for faixa, lista in faixas.items():
        if lista:
            ac = sum(1 for r in lista if r["acertou"])
            metricas_faixas[faixa] = {
                "total": len(lista),
                "acertos": ac,
                "taxa": f"{ac / len(lista) * 100:.1f}%",
            }
    
    # Sinais operáveis (confiança >= mínima)
    operaveis = [r for r in resultados if r["confianca"] >= CONFIANCA_MINIMA]
    acertos_operaveis = sum(1 for r in operaveis if r["acertou"])
    
    return {
        "ok": True,
        "tipo_evento": tipo_evento,
        "periodo": {
            "eventos_analisados": len(historico),
            "previsoes_geradas": total,
        },
        "metricas_gerais": {
            "total": total,
            "acertos": acertos,
            "erros": total - acertos,
            "taxa_acerto": f"{acertos / total * 100:.1f}%",
        },
        "metricas_operaveis": {
            "descricao": f"Sinais com confiança >= {CONFIANCA_MINIMA}%",
            "total": len(operaveis),
            "acertos": acertos_operaveis,
            "taxa_acerto": f"{acertos_operaveis / len(operaveis) * 100:.1f}%" if operaveis else "N/A",
        },
        "por_faixa_confianca": metricas_faixas,
        "ultimos_10": resultados[-10:],
    }


# ══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════════

async def _carregar_historico_recente(tipo_evento: str, limite: int = 80) -> List[Dict]:
    """Carrega histórico recente do banco."""
    return await db.listar_palpita_resultados(tipo_evento=tipo_evento, limite=limite)


def _extrair_valores(historico: List[Dict]) -> List[float]:
    """Extrai valores numéricos do histórico."""
    import re
    
    valores = []
    for row in historico:
        # Tentar contagem_final
        cf = row.get("contagem_final")
        if cf is not None:
            try:
                valores.append(float(cf))
                continue
            except (TypeError, ValueError):
                pass
        
        # Tentar extrair do label
        label = row.get("resultado_label") or ""
        match = re.search(r"(\d+)", label)
        if match:
            valores.append(float(match.group(1)))
    
    return valores


def _extrair_limiar(row: Dict) -> Optional[int]:
    """Extrai limiar de um registro."""
    import re
    
    label = row.get("opcao_mais_de_label") or row.get("opcao_ate_label") or ""
    match = re.search(r"(\d+)", str(label))
    return int(match.group(1)) if match else None


def _extrair_resultado(row: Dict, tipo_evento: str) -> Optional[str]:
    """Extrai resultado (lado vencedor) de um registro."""
    label = (row.get("resultado_label") or "").lower()
    
    if tipo_evento in ("rua", "rodovia"):
        if "mais" in label:
            return "MAIS_DE"
        elif "até" in label or "ate" in label:
            return "ATE"
    elif tipo_evento == "bitcoin":
        if "sobe" in label or "alta" in label:
            return "SOBE"
        elif "desce" in label or "baixa" in label:
            return "DESCE"
    
    return None


# ══════════════════════════════════════════════════════════════════════════════
# CLI PARA TESTES
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    
    async def main():
        print("=" * 60)
        print("  GERADOR DE SINAIS INTELIGENTE - TESTE")
        print("=" * 60)
        
        if len(sys.argv) > 1 and sys.argv[1] == "backtest":
            tipo = sys.argv[2] if len(sys.argv) > 2 else "rua"
            limite = int(sys.argv[3]) if len(sys.argv) > 3 else 200
            
            print(f"\n🔄 Executando backtest ({tipo}, {limite} eventos)...\n")
            resultado = await backtest(tipo, limite)
            
            if not resultado.get("ok"):
                print(f"❌ Erro: {resultado.get('erro')}")
                return
            
            print(f"📊 RESULTADOS DO BACKTEST")
            print(f"   Tipo: {resultado['tipo_evento']}")
            print(f"   Eventos: {resultado['periodo']['eventos_analisados']}")
            print(f"   Previsões: {resultado['metricas_gerais']['total']}")
            print(f"\n📈 MÉTRICAS GERAIS:")
            mg = resultado['metricas_gerais']
            print(f"   Acertos: {mg['acertos']}/{mg['total']} ({mg['taxa_acerto']})")
            
            print(f"\n📊 SINAIS OPERÁVEIS (confiança >= {CONFIANCA_MINIMA}%):")
            mo = resultado['metricas_operaveis']
            print(f"   Acertos: {mo['acertos']}/{mo['total']} ({mo['taxa_acerto']})")
            
            print(f"\n📊 POR FAIXA DE CONFIANÇA:")
            for faixa, m in resultado.get("por_faixa_confianca", {}).items():
                print(f"   {faixa}%: {m['acertos']}/{m['total']} ({m['taxa']})")
        
        else:
            tipo = sys.argv[1] if len(sys.argv) > 1 else "rua"
            
            print(f"\n🔍 Gerando sinal ({tipo})...\n")
            sinal = await gerar_sinal(tipo)
            
            print(f"🎯 SINAL: {sinal['sinal']}")
            print(f"📊 Confiança: {sinal['confianca']}%")
            print(f"📈 Score: {sinal['score']:.4f}")
            print(f"💬 Motivo: {sinal['motivo']}")
            print(f"✅ Pode operar: {'Sim' if sinal['pode_operar'] else 'Não'}")
            
            print(f"\n📋 Indicadores:")
            for nome, dados in sinal.get("indicadores", {}).items():
                print(f"   {nome}: {dados}")
            
            print(f"\n📍 Contexto: {sinal.get('contexto', {})}")
    
    asyncio.run(main())
