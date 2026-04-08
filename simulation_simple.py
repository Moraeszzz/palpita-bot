"""
simulation_simple.py — Sistema de Simulação Simplificado

Substitui o simulation_lab.py complexo por uma abordagem clara e direta:

1. Carrega histórico de resultados resolvidos
2. Aplica estratégias de previsão
3. Calcula métricas de performance
4. Identifica padrões que funcionam

Endpoints:
  GET  /api/simulacao/resumo    — Resumo rápido de performance
  POST /api/simulacao/executar  — Executa simulação completa
  GET  /api/simulacao/padroes   — Padrões identificados
  GET  /api/simulacao/recomendacoes — Recomendações do sistema
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import aiosqlite

import database as db
from intelligent_learning_engine import (
    get_engine,
    ContextAnalyzer,
    PatternDetector,
    LearningConfig,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# ESTRUTURAS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SimulationResult:
    """Resultado de uma simulação."""
    tipo_evento: str
    total_eventos: int
    acertos: int
    erros: int
    taxa_acerto: float
    por_dia_semana: Dict[int, Dict[str, Any]]
    por_faixa_horaria: Dict[str, Dict[str, Any]]
    por_local: Dict[str, Dict[str, Any]]
    padroes_detectados: List[Dict[str, Any]]
    recomendacoes: List[str]


# ══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES PRINCIPAIS
# ══════════════════════════════════════════════════════════════════════════════

async def executar_simulacao(
    tipo_evento: Optional[str] = None,
    limite: int = 500,
    data_inicio: Optional[str] = None,
    data_fim: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executa simulação completa sobre o histórico.
    
    Args:
        tipo_evento: "rua", "rodovia", "bitcoin" ou None para todos
        limite: Máximo de eventos por tipo
        data_inicio: Filtro de data (YYYY-MM-DD)
        data_fim: Filtro de data (YYYY-MM-DD)
    
    Returns:
        Dict com resultados por tipo e métricas agregadas
    """
    tipos = [tipo_evento] if tipo_evento else ["rua", "rodovia", "bitcoin"]
    resultados = {}
    
    config = LearningConfig()
    context_analyzer = ContextAnalyzer(config)
    engine = await get_engine()
    
    for tipo in tipos:
        # Carregar dados
        dados = await _carregar_dados_simulacao(tipo, limite, data_inicio, data_fim)
        
        if len(dados) < 30:
            resultados[tipo] = {
                "ok": False,
                "erro": f"Dados insuficientes ({len(dados)} eventos, mínimo 30)",
                "eventos_encontrados": len(dados),
            }
            continue
        
        # Analisar
        resultado = await _analisar_tipo(tipo, dados, context_analyzer, engine)
        resultados[tipo] = resultado
    
    # Resumo geral
    total_eventos = sum(r.get("total_eventos", 0) for r in resultados.values() if isinstance(r, dict))
    total_acertos = sum(r.get("acertos", 0) for r in resultados.values() if isinstance(r, dict) and r.get("ok", True))
    total_erros = sum(r.get("erros", 0) for r in resultados.values() if isinstance(r, dict) and r.get("ok", True))
    
    return {
        "ok": True,
        "executado_em": datetime.now(timezone.utc).isoformat(),
        "filtros": {
            "tipo_evento": tipo_evento,
            "limite": limite,
            "data_inicio": data_inicio,
            "data_fim": data_fim,
        },
        "resumo_geral": {
            "total_eventos": total_eventos,
            "acertos": total_acertos,
            "erros": total_erros,
            "taxa_acerto": f"{total_acertos / (total_acertos + total_erros) * 100:.1f}%" if (total_acertos + total_erros) > 0 else "N/A",
        },
        "por_tipo": resultados,
    }


async def _carregar_dados_simulacao(
    tipo_evento: str,
    limite: int,
    data_inicio: Optional[str],
    data_fim: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Carrega dados para simulação com comparação válida:
    somente mercados com análise resolvida (CERTO/ERRADO) no tipo.

    Isso evita ruído de snapshots OPEN, linhas incompletas ou registros extras
    que distorciam a taxa de acerto no painel smart.
    """
    tabela_analise = {
        "rua": "rua_analise_previsao",
        "rodovia": "rodovia_analise_previsao",
        "bitcoin": "bitcoin_analise_previsao",
    }.get((tipo_evento or "").strip().lower())
    if not tabela_analise:
        return []

    lim = max(50, min(int(limite), 2000))
    where_data = ""
    params: list[Any] = [tipo_evento]
    if data_inicio:
        where_data += " AND date(COALESCE(p.round_opens_at, p.resolved_at, a.resolvido_em, a.criado_em), 'localtime') >= date(?, 'localtime')"
        params.append(str(data_inicio))
    if data_fim:
        where_data += " AND date(COALESCE(p.round_opens_at, p.resolved_at, a.resolvido_em, a.criado_em), 'localtime') <= date(?, 'localtime')"
        params.append(str(data_fim))

    sql = f"""
        SELECT
            p.market_id,
            p.tipo_evento,
            p.round_opens_at,
            p.round_closes_at,
            p.resolved_at,
            p.rodovia_local AS palpita_rodovia_local,
            p.resultado_label,
            p.contagem_final,
            p.opcao_mais_de_label,
            p.opcao_ate_label,
            p.resultado_selection_id,
            a.acerto_analise
        FROM {tabela_analise} a
        INNER JOIN palpita_resultado_rodada p
          ON p.market_id = a.market_id AND p.tipo_evento = ?
        WHERE a.acerto_analise IN ('CERTO', 'ERRADO')
        {where_data}
        ORDER BY COALESCE(p.resolved_at, p.round_closes_at, p.round_opens_at) DESC
        LIMIT ?
    """
    params.append(lim)

    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(sql, tuple(params))
        rows = [dict(r) for r in await cur.fetchall()]

    # Deduplicação defensiva por market_id (caso de dados históricos sujos).
    seen: set[int] = set()
    out: List[Dict[str, Any]] = []
    for r in rows:
        try:
            mid = int(r.get("market_id") or 0)
        except (TypeError, ValueError):
            continue
        if mid <= 0 or mid in seen:
            continue
        seen.add(mid)
        out.append(r)
    return out


async def _analisar_tipo(
    tipo_evento: str,
    dados: List[Dict[str, Any]],
    context_analyzer: ContextAnalyzer,
    engine,
) -> Dict[str, Any]:
    """Analisa dados de um tipo específico."""
    
    # Contadores
    total = len(dados)
    acertos = 0
    erros = 0
    
    por_dia_semana: Dict[int, Dict[str, int]] = defaultdict(lambda: {"acertos": 0, "erros": 0, "total": 0})
    por_faixa_horaria: Dict[str, Dict[str, int]] = defaultdict(lambda: {"acertos": 0, "erros": 0, "total": 0})
    por_local: Dict[str, Dict[str, int]] = defaultdict(lambda: {"acertos": 0, "erros": 0, "total": 0})
    
    # Extrair sequência de resultados
    resultados_seq = []
    valores_seq = []
    
    for i, row in enumerate(dados):
        # Extrair contexto temporal
        dt = _parse_datetime(row.get("round_opens_at"))
        if dt:
            dia_semana = dt.weekday()
            faixa_hora = f"{dt.hour:02d}:00"
        else:
            dia_semana = 0
            faixa_hora = "12:00"
        
        # Extrair local
        local = _extrair_local(row, tipo_evento)
        
        # Extrair resultado real
        resultado_real = _extrair_lado_vencedor(row, tipo_evento)
        if not resultado_real:
            continue
        
        resultados_seq.append(resultado_real)
        
        # Extrair valor numérico
        valor = _extrair_valor_numerico(row)
        if valor is not None:
            valores_seq.append(valor)
        
        # Comparação principal: usar resultado real já resolvido da análise gravada.
        # Isso evita "comparação indevida" com dados extras/snapshots.
        acerto_tag = str(row.get("acerto_analise") or "").strip().upper()
        if acerto_tag == "CERTO":
            acertou = True
        elif acerto_tag == "ERRADO":
            acertou = False
        else:
            # Fallback legado: simular previsão apenas se a linha não trouxer acerto explícito.
            if i < 30:
                continue
            hist_anterior = dados[i-30:i]
            valores_anteriores = [_extrair_valor_numerico(r) for r in hist_anterior if _extrair_valor_numerico(r) is not None]
            limiar = _extrair_limiar(row)
            previsao = await engine.gerar_previsao(
                tipo_evento=tipo_evento,
                local=local,
                valores_recentes=valores_anteriores[-20:] if valores_anteriores else None,
                limiar=limiar,
            )
            if previsao.sinal == "NEUTRO":
                continue
            acertou = previsao.sinal == resultado_real
        
        if acertou:
            acertos += 1
        else:
            erros += 1
        
        # Atualizar contadores por dimensão
        por_dia_semana[dia_semana]["total"] += 1
        por_faixa_horaria[faixa_hora]["total"] += 1
        por_local[local]["total"] += 1
        
        if acertou:
            por_dia_semana[dia_semana]["acertos"] += 1
            por_faixa_horaria[faixa_hora]["acertos"] += 1
            por_local[local]["acertos"] += 1
        else:
            por_dia_semana[dia_semana]["erros"] += 1
            por_faixa_horaria[faixa_hora]["erros"] += 1
            por_local[local]["erros"] += 1
    
    # Calcular taxas
    taxa_geral = acertos / (acertos + erros) if (acertos + erros) > 0 else 0
    
    # Formatar resultados por dimensão
    dias_formatados = {}
    for dia, stats in por_dia_semana.items():
        if stats["total"] > 0:
            dias_formatados[_nome_dia_semana(dia)] = {
                **stats,
                "taxa": f"{stats['acertos'] / stats['total'] * 100:.1f}%",
            }
    
    faixas_formatadas = {}
    for faixa, stats in sorted(por_faixa_horaria.items()):
        if stats["total"] > 0:
            faixas_formatadas[faixa] = {
                **stats,
                "taxa": f"{stats['acertos'] / stats['total'] * 100:.1f}%",
            }
    
    locais_formatados = {}
    for local, stats in por_local.items():
        if stats["total"] >= 5:  # Mínimo para relevância
            locais_formatados[local] = {
                **stats,
                "taxa": f"{stats['acertos'] / stats['total'] * 100:.1f}%",
            }
    
    # Detectar padrões
    padroes = _detectar_padroes(resultados_seq, valores_seq, tipo_evento)
    
    # Gerar recomendações
    recomendacoes = _gerar_recomendacoes(
        tipo_evento,
        taxa_geral,
        dias_formatados,
        faixas_formatadas,
        locais_formatados,
        padroes,
    )
    
    return {
        "ok": True,
        "total_eventos": total,
        "eventos_analisados": acertos + erros,
        "acertos": acertos,
        "erros": erros,
        "taxa_acerto": f"{taxa_geral * 100:.1f}%",
        "taxa_decimal": round(taxa_geral, 4),
        "analise_por_dia_semana": dias_formatados,
        "analise_por_faixa_horaria": faixas_formatadas,
        "analise_por_local": locais_formatados,
        "padroes_detectados": padroes,
        "recomendacoes": recomendacoes,
    }


def _detectar_padroes(
    resultados: List[str],
    valores: List[float],
    tipo_evento: str,
) -> List[Dict[str, Any]]:
    """Detecta padrões relevantes nos dados."""
    padroes = []
    
    if not resultados:
        return padroes
    
    # 1. Padrão de distribuição
    contagem = defaultdict(int)
    for r in resultados:
        contagem[r] += 1
    
    total = len(resultados)
    distribuicao = {k: v / total for k, v in contagem.items()}
    
    # Verificar desbalanceamento
    for lado, taxa in distribuicao.items():
        if taxa > 0.6:
            padroes.append({
                "tipo": "distribuicao_desbalanceada",
                "descricao": f"{lado} ocorre em {taxa*100:.0f}% dos casos",
                "impacto": "alto",
                "sugestao": f"Considerar viés para {lado} na análise",
            })
    
    # 2. Padrão de streak
    streak_atual = 1
    max_streak = 1
    direcao_max = resultados[0] if resultados else None
    
    for i in range(1, len(resultados)):
        if resultados[i] == resultados[i-1]:
            streak_atual += 1
            if streak_atual > max_streak:
                max_streak = streak_atual
                direcao_max = resultados[i]
        else:
            streak_atual = 1
    
    if max_streak >= 5:
        padroes.append({
            "tipo": "streak_longo",
            "descricao": f"Streak máximo de {max_streak} eventos consecutivos ({direcao_max})",
            "impacto": "medio",
            "sugestao": "Streaks longos indicam possível reversão",
        })
    
    # 3. Padrão de alternância
    if len(resultados) >= 10:
        alternacoes = sum(1 for i in range(1, len(resultados)) if resultados[i] != resultados[i-1])
        taxa_alt = alternacoes / (len(resultados) - 1)
        
        if taxa_alt > 0.7:
            padroes.append({
                "tipo": "alta_alternancia",
                "descricao": f"Taxa de alternância de {taxa_alt*100:.0f}%",
                "impacto": "alto",
                "sugestao": "Padrão zig-zag detectado - apostar no oposto do último",
            })
        elif taxa_alt < 0.3:
            padroes.append({
                "tipo": "baixa_alternancia",
                "descricao": f"Taxa de alternância de apenas {taxa_alt*100:.0f}%",
                "impacto": "medio",
                "sugestao": "Tendência a repetir resultados - seguir a tendência",
            })
    
    # 4. Padrão nos valores (se disponíveis)
    if len(valores) >= 20:
        media = np.mean(valores)
        desvio = np.std(valores)
        
        # Volatilidade
        cv = desvio / media if media > 0 else 0
        if cv > 0.15:
            padroes.append({
                "tipo": "alta_volatilidade",
                "descricao": f"Coeficiente de variação de {cv*100:.0f}%",
                "impacto": "medio",
                "sugestao": "Valores muito variáveis - aumentar margem de segurança",
            })
        
        # Tendência
        if len(valores) >= 10:
            x = np.arange(len(valores[-10:]))
            tendencia = np.polyfit(x, valores[-10:], 1)[0]
            
            if abs(tendencia) > media * 0.02:
                direcao = "alta" if tendencia > 0 else "baixa"
                padroes.append({
                    "tipo": "tendencia",
                    "descricao": f"Tendência de {direcao} detectada nos últimos valores",
                    "impacto": "alto",
                    "sugestao": f"Valores em {direcao} - considerar na previsão",
                })
    
    return padroes


def _gerar_recomendacoes(
    tipo_evento: str,
    taxa_geral: float,
    por_dia: Dict,
    por_faixa: Dict,
    por_local: Dict,
    padroes: List[Dict],
) -> List[str]:
    """Gera recomendações baseadas na análise."""
    recomendacoes = []
    
    # 1. Avaliação geral
    if taxa_geral >= 0.6:
        recomendacoes.append(
            f"✅ Taxa de acerto de {taxa_geral*100:.0f}% está acima do esperado. "
            "Sistema funcionando bem para este tipo de evento."
        )
    elif taxa_geral >= 0.5:
        recomendacoes.append(
            f"⚠️ Taxa de acerto de {taxa_geral*100:.0f}% está próxima do aleatório. "
            "Considerar aumentar filtros de confiança."
        )
    else:
        recomendacoes.append(
            f"❌ Taxa de acerto de {taxa_geral*100:.0f}% está abaixo do esperado. "
            "Revisar estratégia ou pausar operações."
        )
    
    # 2. Melhores dias
    if por_dia:
        melhor_dia = max(por_dia.items(), key=lambda x: x[1].get("acertos", 0) / max(x[1].get("total", 1), 1))
        pior_dia = min(por_dia.items(), key=lambda x: x[1].get("acertos", 0) / max(x[1].get("total", 1), 1))
        
        if melhor_dia[1]["total"] >= 10:
            recomendacoes.append(
                f"📅 Melhor dia: {melhor_dia[0]} ({melhor_dia[1]['taxa']} de acerto). "
                "Considerar aumentar operações neste dia."
            )
        
        if pior_dia[1]["total"] >= 10 and pior_dia[0] != melhor_dia[0]:
            taxa_pior = pior_dia[1]["acertos"] / pior_dia[1]["total"]
            if taxa_pior < 0.45:
                recomendacoes.append(
                    f"⚠️ Pior dia: {pior_dia[0]} ({pior_dia[1]['taxa']} de acerto). "
                    "Considerar reduzir ou evitar operações."
                )
    
    # 3. Melhores horários
    if por_faixa:
        faixas_validas = [(k, v) for k, v in por_faixa.items() if v["total"] >= 5]
        if faixas_validas:
            melhor_faixa = max(faixas_validas, key=lambda x: x[1]["acertos"] / x[1]["total"])
            
            recomendacoes.append(
                f"🕐 Melhor horário: {melhor_faixa[0]} ({melhor_faixa[1]['taxa']} de acerto). "
                "Horário mais favorável para operações."
            )
    
    # 4. Baseado em padrões
    for padrao in padroes:
        if padrao.get("impacto") == "alto":
            recomendacoes.append(f"📊 {padrao['sugestao']}")
    
    # 5. Recomendação geral
    if not recomendacoes:
        recomendacoes.append(
            "ℹ️ Dados insuficientes para recomendações específicas. "
            "Continue coletando dados para análise mais precisa."
        )
    
    return recomendacoes


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINT: RESUMO RÁPIDO
# ══════════════════════════════════════════════════════════════════════════════

async def get_resumo() -> Dict[str, Any]:
    """Retorna resumo rápido de performance (sem simulação completa)."""
    resumo = {}
    
    for tipo in ["rua", "rodovia", "bitcoin"]:
        # Contar do histórico de análises
        stats = await _contar_acertos_erros_rapido(tipo)
        resumo[tipo] = stats
    
    # Total
    total_acertos = sum(r.get("acertos", 0) for r in resumo.values())
    total_erros = sum(r.get("erros", 0) for r in resumo.values())
    total = total_acertos + total_erros
    
    return {
        "ok": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "por_tipo": resumo,
        "total": {
            "eventos": total,
            "acertos": total_acertos,
            "erros": total_erros,
            "taxa_acerto": f"{total_acertos / total * 100:.1f}%" if total > 0 else "N/A",
        },
    }


async def _contar_acertos_erros_rapido(tipo_evento: str) -> Dict[str, Any]:
    """Conta acertos/erros rapidamente das tabelas de análise."""
    tabela = {
        "rua": "rua_analise_previsao",
        "rodovia": "rodovia_analise_previsao",
        "bitcoin": "bitcoin_analise_previsao",
    }.get(tipo_evento)
    
    if not tabela:
        return {
            "acertos": 0,
            "erros": 0,
            "total": 0,
            "total_eventos": 0,
            "taxa": "N/A",
            "taxa_acerto": "N/A",
        }
    
    async with aiosqlite.connect(db.DB_PATH) as conn:
        try:
            cur = await conn.execute(f"""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN acerto_analise = 'CERTO' THEN 1 ELSE 0 END) as acertos,
                    SUM(CASE WHEN acerto_analise = 'ERRADO' THEN 1 ELSE 0 END) as erros
                FROM {tabela}
                WHERE acerto_analise IN ('CERTO', 'ERRADO')
            """)
            row = await cur.fetchone()
            
            total = row[0] or 0
            acertos = row[1] or 0
            erros = row[2] or 0
            
            taxa_fmt = f"{acertos / total * 100:.1f}%" if total > 0 else "N/A"
            return {
                "total": total,
                "total_eventos": total,  # compatibilidade com frontend do resumo
                "acertos": acertos,
                "erros": erros,
                "taxa": taxa_fmt,
                "taxa_acerto": taxa_fmt,  # compatibilidade com frontend do resumo
            }
        except Exception as e:
            logger.warning(f"Erro ao contar {tipo_evento}: {e}")
            return {
                "acertos": 0,
                "erros": 0,
                "total": 0,
                "total_eventos": 0,
                "taxa": "N/A",
                "taxa_acerto": "N/A",
                "erro": str(e),
            }


# ══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ══════════════════════════════════════════════════════════════════════════════

def _parse_datetime(val: Any) -> Optional[datetime]:
    """Parse datetime de string."""
    if not val:
        return None
    
    try:
        s = str(val).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s)
    except:
        return None


def _extrair_local(row: Dict, tipo_evento: str) -> str:
    """Extrai nome do local."""
    if tipo_evento == "bitcoin":
        return "bitcoin"
    
    local = row.get("rodovia_local") or row.get("palpita_rodovia_local") or ""
    return local.strip() if local else tipo_evento


def _extrair_lado_vencedor(row: Dict, tipo_evento: str) -> Optional[str]:
    """Extrai lado vencedor (MAIS_DE, ATE, SOBE, DESCE)."""
    import re
    
    label = (row.get("resultado_label") or "").lower()
    
    if tipo_evento in ("rua", "rodovia"):
        if re.search(r"mais\s+de", label) or (label.startswith("mais") and "de" in label):
            return "MAIS_DE"
        if re.search(r"at[eé]", label):
            return "ATE"
    elif tipo_evento == "bitcoin":
        if "sobe" in label or "alta" in label:
            return "SOBE"
        if "desce" in label or "baixa" in label:
            return "DESCE"
    
    return None


def _extrair_valor_numerico(row: Dict) -> Optional[float]:
    """Extrai valor numérico do resultado."""
    import re
    
    # Tentar contagem_final
    cf = row.get("contagem_final")
    if cf is not None:
        try:
            return float(cf)
        except:
            pass
    
    # Tentar do label
    label = row.get("resultado_label") or ""
    match = re.search(r"(\d+)", str(label))
    if match:
        return float(match.group(1))
    
    return None


def _extrair_limiar(row: Dict) -> Optional[int]:
    """Extrai limiar de decisão."""
    import re
    
    label = row.get("opcao_mais_de_label") or row.get("opcao_ate_label") or ""
    match = re.search(r"(\d+)", str(label))
    return int(match.group(1)) if match else None


def _nome_dia_semana(dia: int) -> str:
    """Retorna nome do dia da semana."""
    nomes = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]
    return nomes[dia] if 0 <= dia < 7 else f"Dia {dia}"


# ══════════════════════════════════════════════════════════════════════════════
# ROTAS FASTAPI (Router)
# ══════════════════════════════════════════════════════════════════════════════

from fastapi import APIRouter, Query as FastAPIQuery

router = APIRouter(prefix="/api/simulacao-smart", tags=["simulacao-smart"])


@router.get("/resumo")
async def api_simulacao_resumo():
    """Resumo rápido de performance."""
    return await get_resumo()


@router.get("/executar")
@router.post("/executar")
async def api_simulacao_executar(
    tipo: Optional[str] = FastAPIQuery(None, description="rua, rodovia, bitcoin ou vazio para todos"),
    limite: int = FastAPIQuery(500, ge=50, le=2000),
    data_inicio: Optional[str] = FastAPIQuery(None, description="YYYY-MM-DD"),
    data_fim: Optional[str] = FastAPIQuery(None, description="YYYY-MM-DD"),
):
    """Executa simulação completa."""
    return await executar_simulacao(
        tipo_evento=tipo,
        limite=limite,
        data_inicio=data_inicio,
        data_fim=data_fim,
    )


@router.get("/padroes")
async def api_simulacao_padroes(
    tipo: str = FastAPIQuery("rua", description="Tipo de evento"),
    limite: int = FastAPIQuery(200, ge=50, le=500),
):
    """Retorna padrões detectados."""
    dados = await _carregar_dados_simulacao(tipo, limite, None, None)
    
    if len(dados) < 30:
        return {"ok": False, "erro": "Dados insuficientes"}
    
    resultados = [_extrair_lado_vencedor(d, tipo) for d in dados]
    resultados = [r for r in resultados if r]
    
    valores = [_extrair_valor_numerico(d) for d in dados]
    valores = [v for v in valores if v is not None]
    
    padroes = _detectar_padroes(resultados, valores, tipo)
    
    return {
        "ok": True,
        "tipo": tipo,
        "eventos_analisados": len(resultados),
        "padroes": padroes,
    }


@router.get("/estatisticas-aprendizado")
async def api_estatisticas_aprendizado(
    tipo: str = FastAPIQuery("rua", description="Tipo de evento"),
):
    """Retorna estatísticas do motor de aprendizado."""
    from smart_signal_generator import get_estatisticas
    return await get_estatisticas(tipo)


@router.get("/sugestao-ajuste")
async def api_sugestao_ajuste(
    tipo: str = FastAPIQuery("rua", description="Tipo de evento"),
    min_amostras: int = FastAPIQuery(100, ge=1, le=200),
):
    """Gera sugestão de ajuste de pesos (sem aplicar)."""
    engine = await get_engine()
    sugestao = engine.gerar_sugestoes_ajuste(tipo, min_amostras=min_amostras)
    diag = sugestao.get("diagnostico") or {}
    if not sugestao.get("itens") and int(diag.get("total_indicadores") or 0) == 0:
        backfill = await engine.backfill_stats_indicadores(tipo, limite=5000, resetar=True)
        sugestao = engine.gerar_sugestoes_ajuste(tipo, min_amostras=min_amostras)
        sugestao["backfill"] = backfill
    return sugestao


@router.post("/aplicar-ajuste")
async def api_aplicar_ajuste(
    tipo: str = FastAPIQuery("rua", description="Tipo de evento"),
    min_amostras: int = FastAPIQuery(100, ge=1, le=200),
):
    """Aplica ajuste sugerido de pesos para o tipo."""
    engine = await get_engine()
    return await engine.aplicar_sugestoes_ajuste(tipo, min_amostras=min_amostras)


@router.get("/recomendacoes")
async def api_simulacao_recomendacoes(
    tipo: str = FastAPIQuery("rua", description="Tipo de evento"),
):
    """Retorna recomendações baseadas na análise."""
    resultado = await executar_simulacao(tipo_evento=tipo, limite=200)
    
    dados_tipo = resultado.get("por_tipo", {}).get(tipo, {})
    
    return {
        "ok": dados_tipo.get("ok", False),
        "tipo": tipo,
        "recomendacoes": dados_tipo.get("recomendacoes", []),
        "taxa_acerto": dados_tipo.get("taxa_acerto", "0%"),
    }


@router.get("/contexto/{tipo}/{local}")
async def api_contexto_local(
    tipo: str,
    local: str,
    limite: int = FastAPIQuery(100, ge=20, le=300),
):
    """Análise específica por local e contexto temporal."""
    dados = await _carregar_dados_simulacao(tipo, limite, None, None)
    
    # Filtrar por local
    dados_local = [d for d in dados if local.lower() in str(d.get("local", "")).lower()]
    
    if len(dados_local) < 10:
        return {
            "ok": False,
            "erro": f"Dados insuficientes para {local} ({len(dados_local)} eventos)",
        }
    
    # Agrupar por dia/hora
    config = LearningConfig()
    context_analyzer = ContextAnalyzer(config)
    
    por_dia = defaultdict(lambda: {"total": 0, "acertos": 0})
    por_hora = defaultdict(lambda: {"total": 0, "acertos": 0})
    
    for row in dados_local:
        resultado = _extrair_lado_vencedor(row, tipo)
        if not resultado:
            continue
        
        ts_str = row.get("data_hora") or row.get("created_at") or ""
        if not ts_str:
            continue
        
        try:
            if isinstance(ts_str, str):
                if "T" in ts_str:
                    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                else:
                    ts = datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S")
            else:
                ts = ts_str
        except Exception:
            continue
        
        dia = ts.weekday()
        hora = ts.hour
        
        # Simular previsão (aqui simplificado - "mais" se resultado anterior foi "mais")
        acertou = False  # Placeholder
        
        por_dia[dia]["total"] += 1
        por_hora[hora]["total"] += 1
    
    # Formatar resultado
    dias_formatados = {}
    for dia, stats in por_dia.items():
        nome = _nome_dia_semana(dia)
        taxa = f"{(stats['acertos']/stats['total']*100):.1f}%" if stats["total"] > 0 else "N/A"
        dias_formatados[nome] = {
            "eventos": stats["total"],
            "taxa_acerto": taxa,
        }
    
    horas_formatadas = {}
    for hora, stats in por_hora.items():
        taxa = f"{(stats['acertos']/stats['total']*100):.1f}%" if stats["total"] > 0 else "N/A"
        horas_formatadas[f"{hora:02d}:00"] = {
            "eventos": stats["total"],
            "taxa_acerto": taxa,
        }
    
    return {
        "ok": True,
        "tipo": tipo,
        "local": local,
        "eventos_analisados": len(dados_local),
        "por_dia_semana": dias_formatados,
        "por_hora": dict(sorted(horas_formatadas.items())),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    
    async def main():
        print("=" * 60)
        print("  SIMULAÇÃO SIMPLIFICADA")
        print("=" * 60)
        
        if len(sys.argv) > 1:
            tipo = sys.argv[1]
        else:
            tipo = None  # Todos
        
        print(f"\n🔄 Executando simulação {'(' + tipo + ')' if tipo else '(todos)'} ...\n")
        
        resultado = await executar_simulacao(tipo_evento=tipo, limite=300)
        
        print(f"📊 RESUMO GERAL:")
        rg = resultado["resumo_geral"]
        print(f"   Total: {rg['total_eventos']} eventos")
        print(f"   Acertos: {rg['acertos']}")
        print(f"   Taxa: {rg['taxa_acerto']}")
        
        for tipo_r, dados in resultado.get("por_tipo", {}).items():
            if not dados.get("ok", True):
                print(f"\n❌ {tipo_r.upper()}: {dados.get('erro')}")
                continue
            
            print(f"\n📈 {tipo_r.upper()}:")
            print(f"   Taxa de acerto: {dados['taxa_acerto']}")
            print(f"   Eventos: {dados['eventos_analisados']}")
            
            if dados.get("recomendacoes"):
                print(f"\n   💡 Recomendações:")
                for rec in dados["recomendacoes"][:3]:
                    print(f"      {rec}")
    
    asyncio.run(main())
