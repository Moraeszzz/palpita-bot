"""
intelligent_learning_engine.py — Motor de Aprendizado Inteligente

Sistema unificado que:
1. Aprende com erros e acertos históricos
2. Identifica padrões por contexto (dia, hora, local, fluxo)
3. Ajusta pesos dinamicamente com base em performance
4. Fornece previsões com confiança calibrada

Arquitetura:
- ContextAnalyzer: Analisa contexto temporal e de fluxo
- PatternLearner: Aprende padrões de sequências
- AdaptiveWeightManager: Ajusta pesos com base em feedback
- ConfidenceCalibrator: Calibra confiança com base em acurácia histórica
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Optional, Tuple, List, Dict
import math

import numpy as np
import aiosqlite

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class LearningConfig:
    """Configurações do motor de aprendizado."""
    # Decaimento temporal: eventos mais recentes têm mais peso
    decay_factor: float = 0.95
    
    # Mínimo de amostras para confiar em um padrão
    min_samples_confidence: int = 10
    
    # Janela de análise (dias)
    analysis_window_days: int = 30
    
    # Peso mínimo para um indicador
    min_weight: float = 0.1
    
    # Peso máximo para um indicador
    max_weight: float = 3.0
    
    # Taxa de aprendizado
    learning_rate: float = 0.15
    
    # Faixas horárias (minutos)
    time_slot_minutes: int = 30


def get_config() -> LearningConfig:
    """Carrega configurações do ambiente."""
    return LearningConfig(
        decay_factor=float(os.environ.get("LEARNING_DECAY", "0.95")),
        min_samples_confidence=int(os.environ.get("LEARNING_MIN_SAMPLES", "10")),
        analysis_window_days=int(os.environ.get("LEARNING_WINDOW_DAYS", "30")),
        learning_rate=float(os.environ.get("LEARNING_RATE", "0.15")),
        time_slot_minutes=int(os.environ.get("LEARNING_TIME_SLOT", "30")),
    )


# ══════════════════════════════════════════════════════════════════════════════
# ESTRUTURAS DE DADOS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ContextKey:
    """Chave de contexto para agrupamento."""
    tipo_evento: str  # rua, rodovia, bitcoin
    local: str  # nome da rodovia, rua, ou "bitcoin"
    dia_semana: int  # 0-6 (seg-dom)
    faixa_hora: str  # "08:00", "08:30", etc.
    
    def __hash__(self):
        return hash((self.tipo_evento, self.local, self.dia_semana, self.faixa_hora))
    
    def to_key(self) -> str:
        return f"{self.tipo_evento}|{self.local}|{self.dia_semana}|{self.faixa_hora}"
    
    @classmethod
    def from_key(cls, key: str) -> "ContextKey":
        parts = key.split("|")
        return cls(
            tipo_evento=parts[0],
            local=parts[1],
            dia_semana=int(parts[2]),
            faixa_hora=parts[3],
        )


@dataclass
class PatternStats:
    """Estatísticas de um padrão."""
    acertos: int = 0
    erros: int = 0
    total: int = 0
    taxa_acerto: float = 0.5
    confianca: float = 0.0
    ultimo_update: Optional[datetime] = None
    peso_ajustado: float = 1.0
    
    # Histórico recente para análise de tendência
    historico_recente: List[bool] = field(default_factory=list)
    
    def add_resultado(self, acertou: bool, max_historico: int = 50):
        """Adiciona um resultado ao histórico."""
        self.total += 1
        if acertou:
            self.acertos += 1
        else:
            self.erros += 1
        
        self.historico_recente.append(acertou)
        if len(self.historico_recente) > max_historico:
            self.historico_recente = self.historico_recente[-max_historico:]
        
        self._recalcular()
    
    def _recalcular(self):
        """Recalcula métricas."""
        if self.total > 0:
            self.taxa_acerto = self.acertos / self.total
        
        # Confiança baseada em tamanho da amostra
        self.confianca = min(1.0, self.total / 50)
        self.ultimo_update = datetime.now(timezone.utc)
    
    def tendencia_recente(self, janela: int = 10) -> float:
        """Retorna taxa de acerto nos últimos N resultados."""
        if not self.historico_recente:
            return 0.5
        recentes = self.historico_recente[-janela:]
        return sum(recentes) / len(recentes) if recentes else 0.5


@dataclass
class Prediction:
    """Resultado de uma previsão."""
    sinal: str  # "MAIS_DE", "ATE", "SOBE", "DESCE", "NEUTRO"
    confianca: float  # 0.0 a 1.0
    score: float  # -1.0 a 1.0
    motivo: str
    indicadores: Dict[str, Any]
    contexto: Dict[str, Any]
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ══════════════════════════════════════════════════════════════════════════════
# ANALISADOR DE CONTEXTO
# ══════════════════════════════════════════════════════════════════════════════

class ContextAnalyzer:
    """Analisa e extrai contexto de uma situação."""
    
    def __init__(self, config: LearningConfig):
        self.config = config
    
    def extrair_contexto(
        self,
        tipo_evento: str,
        local: str,
        timestamp: Optional[datetime] = None,
    ) -> ContextKey:
        """Extrai chave de contexto de uma situação."""
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        
        # Normalizar local
        local_norm = self._normalizar_local(tipo_evento, local)
        
        # Calcular faixa horária
        faixa = self._calcular_faixa_hora(timestamp)
        
        return ContextKey(
            tipo_evento=tipo_evento.lower(),
            local=local_norm,
            dia_semana=timestamp.weekday(),
            faixa_hora=faixa,
        )
    
    def _normalizar_local(self, tipo: str, local: str) -> str:
        """Normaliza nome do local."""
        if tipo.lower() == "bitcoin":
            return "bitcoin"
        
        # Normalizar: remover acentos, lowercase, limpar
        local_clean = (local or "").strip().lower()
        
        # Mapeamentos comuns
        mapa = {
            "rodovia": "rodovia_geral",
            "rua": "rua_geral",
        }
        
        return local_clean if local_clean else mapa.get(tipo.lower(), tipo.lower())
    
    def _calcular_faixa_hora(self, timestamp: datetime) -> str:
        """Calcula a faixa horária."""
        minuto_slot = (timestamp.minute // self.config.time_slot_minutes) * self.config.time_slot_minutes
        return f"{timestamp.hour:02d}:{minuto_slot:02d}"
    
    def contexto_similar(self, key: ContextKey, tolerancia_horas: int = 1) -> List[str]:
        """Retorna chaves de contextos similares (para interpolação)."""
        similares = []
        hora_base = int(key.faixa_hora.split(":")[0])
        
        for delta in range(-tolerancia_horas, tolerancia_horas + 1):
            nova_hora = (hora_base + delta) % 24
            for minuto in range(0, 60, self.config.time_slot_minutes):
                faixa = f"{nova_hora:02d}:{minuto:02d}"
                nova_key = ContextKey(
                    tipo_evento=key.tipo_evento,
                    local=key.local,
                    dia_semana=key.dia_semana,
                    faixa_hora=faixa,
                )
                similares.append(nova_key.to_key())
        
        return similares


# ══════════════════════════════════════════════════════════════════════════════
# DETECTOR DE PADRÕES
# ══════════════════════════════════════════════════════════════════════════════

class PatternDetector:
    """Detecta padrões em sequências de resultados."""
    
    @staticmethod
    def detectar_streak(resultados: List[str], minimo: int = 3) -> Dict[str, Any]:
        """
        Detecta sequências consecutivas (streaks).
        
        Args:
            resultados: Lista de resultados ("MAIS_DE", "ATE", etc.)
            minimo: Mínimo de repetições para considerar streak
        
        Returns:
            Dict com informações do streak detectado
        """
        if len(resultados) < minimo:
            return {"detectado": False, "tamanho": 0, "direcao": None}
        
        # Contar streak atual (do mais recente para trás)
        streak = 1
        direcao = resultados[-1] if resultados else None
        
        for i in range(len(resultados) - 2, -1, -1):
            if resultados[i] == direcao:
                streak += 1
            else:
                break
        
        # Calcular probabilidade de reversão baseada em tamanho
        prob_reversao = min(0.85, 0.4 + 0.1 * streak)
        
        return {
            "detectado": streak >= minimo,
            "tamanho": streak,
            "direcao": direcao,
            "prob_reversao": prob_reversao,
            "sinal_sugerido": "ATE" if direcao == "MAIS_DE" else "MAIS_DE" if direcao == "ATE" else "NEUTRO",
        }
    
    @staticmethod
    def detectar_alternancia(resultados: List[str], janela: int = 10) -> Dict[str, Any]:
        """
        Detecta padrão de alternância (zig-zag).
        """
        if len(resultados) < janela:
            return {"detectado": False, "taxa": 0.0}
        
        recentes = resultados[-janela:]
        alternacoes = 0
        
        for i in range(1, len(recentes)):
            if recentes[i] != recentes[i-1]:
                alternacoes += 1
        
        taxa = alternacoes / (len(recentes) - 1) if len(recentes) > 1 else 0
        
        return {
            "detectado": taxa > 0.7,
            "taxa": taxa,
            "proximo_sugerido": recentes[-1],  # Em padrão alternante, oposto do último
        }
    
    @staticmethod
    def calcular_distribuicao(resultados: List[str]) -> Dict[str, float]:
        """Calcula distribuição de resultados."""
        if not resultados:
            return {}
        
        contagem = defaultdict(int)
        for r in resultados:
            contagem[r] += 1
        
        total = len(resultados)
        return {k: v / total for k, v in contagem.items()}
    
    @staticmethod
    def calcular_rsi(valores: List[float], periodo: int = 14) -> float:
        """Calcula RSI de uma série de valores."""
        if len(valores) < periodo + 1:
            return 50.0
        
        arr = np.array(valores[-(periodo + 1):], dtype=float)
        diffs = np.diff(arr)
        
        ganhos = np.where(diffs > 0, diffs, 0.0)
        perdas = np.where(diffs < 0, -diffs, 0.0)
        
        media_ganhos = float(np.mean(ganhos)) if len(ganhos) else 0.0
        media_perdas = float(np.mean(perdas)) if len(perdas) else 1e-12
        
        rs = media_ganhos / media_perdas
        return float(100.0 - (100.0 / (1.0 + rs)))
    
    @staticmethod
    def calcular_zscore(valor: float, valores: List[float]) -> float:
        """Calcula Z-score de um valor em relação à série."""
        if len(valores) < 2:
            return 0.0
        
        media = np.mean(valores)
        desvio = np.std(valores)
        
        if desvio < 1e-9:
            return 0.0
        
        return (valor - media) / desvio


# ══════════════════════════════════════════════════════════════════════════════
# GERENCIADOR DE PESOS ADAPTATIVOS
# ══════════════════════════════════════════════════════════════════════════════

class AdaptiveWeightManager:
    """Gerencia pesos adaptativos baseados em performance."""
    
    def __init__(self, config: LearningConfig):
        self.config = config
        self._pesos: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(lambda: 1.0))
        self._stats: Dict[str, Dict[str, PatternStats]] = defaultdict(lambda: defaultdict(PatternStats))
    
    def get_peso(self, tipo_evento: str, indicador: str) -> float:
        """Retorna peso atual de um indicador."""
        return max(
            self.config.min_weight,
            min(self.config.max_weight, self._pesos[tipo_evento][indicador])
        )
    
    def atualizar_peso(self, tipo_evento: str, indicador: str, acertou: bool):
        """Atualiza peso baseado em feedback."""
        stats = self._stats[tipo_evento][indicador]
        stats.add_resultado(acertou)
        
        # Ajustar peso baseado em taxa de acerto
        taxa = stats.taxa_acerto
        tendencia = stats.tendencia_recente()
        
        # Peso aumenta se acertando, diminui se errando
        # Usa tanto taxa global quanto tendência recente
        ajuste = self.config.learning_rate * (
            0.6 * (taxa - 0.5) + 
            0.4 * (tendencia - 0.5)
        )
        
        novo_peso = self._pesos[tipo_evento][indicador] + ajuste
        self._pesos[tipo_evento][indicador] = max(
            self.config.min_weight,
            min(self.config.max_weight, novo_peso)
        )
        
        stats.peso_ajustado = self._pesos[tipo_evento][indicador]

    def registrar_feedback_sem_ajuste(self, tipo_evento: str, indicador: str, acertou: bool):
        """Atualiza apenas estatísticas do indicador (sem mexer no peso atual)."""
        stats = self._stats[tipo_evento][indicador]
        stats.add_resultado(acertou)
        stats.peso_ajustado = self._pesos[tipo_evento][indicador]

    def sugerir_peso(self, tipo_evento: str, indicador: str) -> float:
        """
        Sugere um novo peso com base nas estatísticas atuais, sem aplicar.
        Mantém limites min/max do config.
        """
        stats = self._stats[tipo_evento][indicador]
        cur = self._pesos[tipo_evento][indicador]
        if stats.total <= 0:
            return cur
        taxa = stats.taxa_acerto
        tendencia = stats.tendencia_recente()
        ajuste = self.config.learning_rate * (
            0.6 * (taxa - 0.5) + 0.4 * (tendencia - 0.5)
        )
        novo = cur + ajuste
        return max(self.config.min_weight, min(self.config.max_weight, novo))
    
    def get_stats(self, tipo_evento: str, indicador: str) -> PatternStats:
        """Retorna estatísticas de um indicador."""
        return self._stats[tipo_evento][indicador]
    
    def to_dict(self) -> Dict[str, Any]:
        """Exporta estado para persistência."""
        return {
            "pesos": {k: dict(v) for k, v in self._pesos.items()},
            "stats": {
                k: {
                    ik: {
                        "acertos": iv.acertos,
                        "erros": iv.erros,
                        "total": iv.total,
                        "taxa_acerto": iv.taxa_acerto,
                        "peso_ajustado": iv.peso_ajustado,
                    }
                    for ik, iv in v.items()
                }
                for k, v in self._stats.items()
            }
        }
    
    def from_dict(self, data: Dict[str, Any]):
        """Restaura estado de persistência."""
        if "pesos" in data:
            for tipo, pesos in data["pesos"].items():
                for ind, peso in pesos.items():
                    self._pesos[tipo][ind] = peso
        
        if "stats" in data:
            for tipo, stats in data["stats"].items():
                for ind, s in stats.items():
                    ps = PatternStats(
                        acertos=s.get("acertos", 0),
                        erros=s.get("erros", 0),
                        total=s.get("total", 0),
                        taxa_acerto=s.get("taxa_acerto", 0.5),
                        peso_ajustado=s.get("peso_ajustado", 1.0),
                    )
                    self._stats[tipo][ind] = ps


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRADOR DE CONFIANÇA
# ══════════════════════════════════════════════════════════════════════════════

class ConfidenceCalibrator:
    """Calibra confiança das previsões com base em acurácia histórica."""
    
    def __init__(self, config: LearningConfig):
        self.config = config
        self._historico_por_faixa: Dict[str, List[Tuple[float, bool]]] = defaultdict(list)
    
    def registrar_resultado(self, tipo_evento: str, confianca_prevista: float, acertou: bool):
        """Registra resultado para calibração."""
        faixa = self._faixa_confianca(confianca_prevista)
        key = f"{tipo_evento}:{faixa}"
        self._historico_por_faixa[key].append((confianca_prevista, acertou))
        
        # Manter apenas últimos 200 por faixa
        if len(self._historico_por_faixa[key]) > 200:
            self._historico_por_faixa[key] = self._historico_por_faixa[key][-200:]
    
    def calibrar(self, tipo_evento: str, confianca_raw: float) -> float:
        """
        Calibra confiança baseada em performance histórica na faixa.
        
        Se o sistema historicamente erra muito quando diz 80% de confiança,
        a confiança calibrada será menor.
        """
        faixa = self._faixa_confianca(confianca_raw)
        key = f"{tipo_evento}:{faixa}"
        
        historico = self._historico_por_faixa.get(key, [])
        
        if len(historico) < self.config.min_samples_confidence:
            # Sem dados suficientes, ser conservador
            return confianca_raw * 0.7
        
        # Calcular acurácia real nessa faixa
        acertos = sum(1 for _, acertou in historico if acertou)
        acuracia_real = acertos / len(historico)
        
        # Calibrar: ajustar confiança para refletir acurácia real
        # Se prevíamos 80% e acertamos 60%, calibrar para ~60%
        fator_calibracao = acuracia_real / max(0.5, confianca_raw)
        
        return min(0.95, confianca_raw * fator_calibracao)
    
    def _faixa_confianca(self, confianca: float) -> str:
        """Agrupa confiança em faixas para calibração."""
        if confianca < 0.4:
            return "baixa"
        elif confianca < 0.6:
            return "media"
        elif confianca < 0.8:
            return "alta"
        return "muito_alta"


# ══════════════════════════════════════════════════════════════════════════════
# MOTOR PRINCIPAL DE APRENDIZADO
# ══════════════════════════════════════════════════════════════════════════════

class IntelligentLearningEngine:
    """
    Motor principal de aprendizado inteligente.
    
    Combina todos os componentes para gerar previsões
    e aprender com resultados.
    """
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.config = get_config()
        # Quando False, só coleta estatísticas e gera sugestão (aplicação manual via endpoint/botão).
        self.auto_apply_weights = str(os.environ.get("LEARNING_AUTO_APPLY", "0")).strip().lower() in (
            "1", "true", "yes", "on"
        )
        
        self.context_analyzer = ContextAnalyzer(self.config)
        self.pattern_detector = PatternDetector()
        self.weight_manager = AdaptiveWeightManager(self.config)
        self.confidence_calibrator = ConfidenceCalibrator(self.config)
        
        # Cache de padrões por contexto
        self._pattern_cache: Dict[str, PatternStats] = {}
        
        # Histórico de resultados por tipo
        self._historico_resultados: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    
    async def inicializar(self):
        """Carrega dados do banco e inicializa o motor."""
        await self._carregar_historico()
        await self._carregar_pesos()
        logger.info("Motor de aprendizado inicializado.")
    
    async def _carregar_historico(self):
        """Carrega histórico de resultados do banco."""
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            
            for tipo in ("rua", "rodovia", "bitcoin"):
                cur = await conn.execute("""
                    SELECT * FROM palpita_resultado_rodada
                    WHERE tipo_evento = ?
                    ORDER BY resolved_at DESC
                    LIMIT 500
                """, (tipo,))
                rows = await cur.fetchall()
                self._historico_resultados[tipo] = [dict(r) for r in rows]
    
    async def _carregar_pesos(self):
        """Carrega pesos salvos do banco."""
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            
            cur = await conn.execute("""
                SELECT estrategia, peso, acertos, erros
                FROM pesos_estrategias
            """)
            rows = await cur.fetchall()
            
            for row in rows:
                # Restaurar estatísticas
                nome = row["estrategia"]
                if ":" in nome:
                    parts = nome.split(":")
                    if len(parts) >= 2:
                        tipo = parts[0]
                        ind = ":".join(parts[1:])
                        self.weight_manager._pesos[tipo][ind] = float(row["peso"] or 1.0)
                        acertos = int(row["acertos"] or 0)
                        erros = int(row["erros"] or 0)
                        total = acertos + erros
                        taxa = (acertos / total) if total > 0 else 0.5
                        self.weight_manager._stats[tipo][ind] = PatternStats(
                            acertos=acertos,
                            erros=erros,
                            total=total,
                            taxa_acerto=taxa,
                            peso_ajustado=float(row["peso"] or 1.0),
                        )

    @staticmethod
    def _slug_indicador(valor: Any) -> str:
        s = str(valor or "").strip().lower()
        if not s:
            return ""
        out = []
        prev_sep = False
        for ch in s:
            if ch.isalnum():
                out.append(ch)
                prev_sep = False
            else:
                if not prev_sep:
                    out.append("_")
                    prev_sep = True
        return "".join(out).strip("_")

    def _indicadores_from_payload(self, tipo_evento: str, payload: Dict[str, Any]) -> set[str]:
        inds: set[str] = set()
        if not isinstance(payload, dict):
            return {"modelo_base"}

        fonte = payload.get("fonte")
        modelo = payload.get("modelo") or payload.get("modelo_aprendizagem")
        if fonte:
            k = self._slug_indicador(fonte)
            if k:
                inds.add(f"fonte:{k}")
        if modelo:
            k = self._slug_indicador(modelo)
            if k:
                inds.add(f"modelo:{k}")

        if bool(payload.get("fallback_estatistico")):
            inds.add("fallback_estatistico")

        ens = payload.get("ensemble_rua")
        if isinstance(ens, dict):
            pesos = ens.get("pesos")
            if isinstance(pesos, dict):
                for nome in pesos.keys():
                    k = self._slug_indicador(nome)
                    if k:
                        inds.add(f"ensemble:{k}")

        for k_tempo in ("fatores_temporais", "fatores_tempo"):
            ft = payload.get(k_tempo)
            if isinstance(ft, dict):
                for nome, valor in ft.items():
                    if isinstance(valor, (int, float, bool)):
                        k = self._slug_indicador(nome)
                        if k:
                            inds.add(f"tempo:{k}")

        # Garante ao menos um indicador base por tipo.
        inds.add("modelo_base")
        return inds

    async def backfill_stats_indicadores(
        self,
        tipo_evento: str,
        *,
        limite: int = 5000,
        resetar: bool = True,
    ) -> dict[str, Any]:
        """
        Reconstrói estatísticas por indicador a partir das análises resolvidas.
        Útil para habilitar sugestões mesmo quando o motor ainda não recebeu
        feedback online suficiente.
        """
        tipo = (tipo_evento or "").strip().lower()
        tabela = {
            "rua": "rua_analise_previsao",
            "rodovia": "rodovia_analise_previsao",
            "bitcoin": "bitcoin_analise_previsao",
        }.get(tipo)
        if not tabela:
            return {"ok": False, "erro": "tipo_evento inválido", "tipo_evento": tipo}

        lim = max(100, min(int(limite), 10000))
        if resetar:
            self.weight_manager._stats[tipo] = defaultdict(PatternStats)

        processadas = 0
        analisadas = 0
        async with aiosqlite.connect(self.db_path) as conn:
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute(
                f"""
                SELECT acerto_analise, payload_json
                FROM {tabela}
                WHERE acerto_analise IN ('CERTO', 'ERRADO')
                ORDER BY COALESCE(resolvido_em, criado_em) DESC
                LIMIT ?
                """,
                (lim,),
            )
            rows = await cur.fetchall()

        for row in rows:
            analisadas += 1
            acertou = str(row["acerto_analise"]).strip().upper() == "CERTO"
            payload_raw = row["payload_json"]
            payload: Dict[str, Any] = {}
            if payload_raw:
                try:
                    payload = json.loads(payload_raw)
                except Exception:
                    payload = {}

            indicadores = self._indicadores_from_payload(tipo, payload)
            if not indicadores:
                indicadores = {"modelo_base"}

            for ind in indicadores:
                self.weight_manager.registrar_feedback_sem_ajuste(tipo, ind, acertou)
                processadas += 1

        await self._persistir_aprendizado(tipo)
        return {
            "ok": True,
            "tipo_evento": tipo,
            "linhas_analisadas": int(analisadas),
            "registros_indicador": int(processadas),
            "indicadores_unicos": int(len(self.weight_manager._stats.get(tipo, {}))),
            "resetar": bool(resetar),
        }
    
    async def gerar_previsao(
        self,
        tipo_evento: str,
        local: str,
        valores_recentes: Optional[List[float]] = None,
        limiar: Optional[int] = None,
    ) -> Prediction:
        """
        Gera uma previsão inteligente.
        
        Args:
            tipo_evento: rua, rodovia, bitcoin
            local: nome específico do local
            valores_recentes: valores numéricos recentes (opcional)
            limiar: limiar de decisão (ex: 82 para "Mais de 82")
        
        Returns:
            Prediction com sinal, confiança e detalhes
        """
        # Extrair contexto
        contexto = self.context_analyzer.extrair_contexto(tipo_evento, local)
        
        # Obter histórico para este tipo
        historico = self._historico_resultados.get(tipo_evento, [])
        
        if len(historico) < 10:
            return Prediction(
                sinal="NEUTRO",
                confianca=0.0,
                score=0.0,
                motivo="Histórico insuficiente para previsão confiável",
                indicadores={},
                contexto={"key": contexto.to_key()},
            )
        
        # Extrair sequência de resultados
        resultados = self._extrair_sequencia_resultados(historico, tipo_evento)
        
        # Extrair valores numéricos
        if valores_recentes is None:
            valores_recentes = self._extrair_valores_numericos(historico)
        
        # Calcular indicadores
        indicadores = self._calcular_indicadores(
            tipo_evento, resultados, valores_recentes, limiar
        )
        
        # Combinar indicadores com pesos
        score, sinal, motivo = self._combinar_indicadores(tipo_evento, indicadores)
        
        # Calcular confiança bruta
        confianca_raw = self._calcular_confianca_bruta(indicadores)
        
        # Calibrar confiança
        confianca = self.confidence_calibrator.calibrar(tipo_evento, confianca_raw)
        
        # Ajustar por padrões de contexto
        stats_contexto = self._pattern_cache.get(contexto.to_key())
        if stats_contexto and stats_contexto.total >= self.config.min_samples_confidence:
            # Ajustar confiança pelo histórico do contexto
            fator_contexto = stats_contexto.taxa_acerto / 0.5
            confianca = min(0.95, confianca * fator_contexto)
        
        return Prediction(
            sinal=sinal,
            confianca=confianca,
            score=score,
            motivo=motivo,
            indicadores=indicadores,
            contexto={
                "key": contexto.to_key(),
                "dia_semana": contexto.dia_semana,
                "faixa_hora": contexto.faixa_hora,
                "local": contexto.local,
            },
        )
    
    def _extrair_sequencia_resultados(
        self, historico: List[Dict], tipo_evento: str
    ) -> List[str]:
        """Extrai sequência de resultados (MAIS_DE, ATE, etc.)."""
        resultados = []
        
        for row in historico:
            label = (row.get("resultado_label") or "").lower()
            
            if tipo_evento in ("rua", "rodovia"):
                if "mais" in label:
                    resultados.append("MAIS_DE")
                elif "até" in label or "ate" in label:
                    resultados.append("ATE")
            elif tipo_evento == "bitcoin":
                if "sobe" in label or "alta" in label:
                    resultados.append("SOBE")
                elif "desce" in label or "baixa" in label:
                    resultados.append("DESCE")
        
        return resultados
    
    def _extrair_valores_numericos(self, historico: List[Dict]) -> List[float]:
        """Extrai valores numéricos do histórico."""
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
            import re
            label = row.get("resultado_label") or ""
            match = re.search(r"(\d+)", label)
            if match:
                valores.append(float(match.group(1)))
        
        return valores
    
    def _calcular_indicadores(
        self,
        tipo_evento: str,
        resultados: List[str],
        valores: List[float],
        limiar: Optional[int],
    ) -> Dict[str, Any]:
        """Calcula todos os indicadores relevantes."""
        indicadores = {}
        
        # Streak
        streak = self.pattern_detector.detectar_streak(resultados)
        indicadores["streak"] = streak
        
        # Alternância
        alternancia = self.pattern_detector.detectar_alternancia(resultados)
        indicadores["alternancia"] = alternancia
        
        # Distribuição
        distribuicao = self.pattern_detector.calcular_distribuicao(resultados[-50:])
        indicadores["distribuicao"] = distribuicao
        
        if valores:
            # RSI
            rsi = self.pattern_detector.calcular_rsi(valores)
            indicadores["rsi"] = {
                "valor": rsi,
                "sobrecomprado": rsi > 70,
                "sobrevendido": rsi < 30,
            }
            
            # Z-score do último valor
            if len(valores) >= 2:
                zscore = self.pattern_detector.calcular_zscore(valores[-1], valores[:-1])
                indicadores["zscore"] = {
                    "valor": zscore,
                    "extremo": abs(zscore) > 2,
                }
            
            # Média e tendência
            media = np.mean(valores[-20:]) if valores else 0
            tendencia = 0
            if len(valores) >= 3:
                x = np.arange(min(10, len(valores)))
                y = np.array(valores[-len(x):])
                tendencia = np.polyfit(x, y, 1)[0]
            
            indicadores["estatisticas"] = {
                "media": float(media),
                "tendencia": float(tendencia),
                "ultimo": valores[-1] if valores else None,
                "limiar": limiar,
            }
        
        return indicadores
    
    def _combinar_indicadores(
        self, tipo_evento: str, indicadores: Dict[str, Any]
    ) -> Tuple[float, str, str]:
        """
        Combina indicadores ponderados para gerar score e sinal.
        
        Returns:
            (score, sinal, motivo)
        """
        score = 0.0
        motivos = []
        
        # Peso: Streak
        streak = indicadores.get("streak", {})
        if streak.get("detectado"):
            peso = self.weight_manager.get_peso(tipo_evento, "streak")
            contribuicao = streak["prob_reversao"] - 0.5
            score += contribuicao * peso
            motivos.append(f"Streak de {streak['tamanho']}x {streak['direcao']}")
        
        # Peso: RSI
        rsi = indicadores.get("rsi", {})
        if rsi:
            peso = self.weight_manager.get_peso(tipo_evento, "rsi")
            if rsi.get("sobrecomprado"):
                score -= 0.3 * peso
                motivos.append(f"RSI sobrecomprado ({rsi['valor']:.0f})")
            elif rsi.get("sobrevendido"):
                score += 0.3 * peso
                motivos.append(f"RSI sobrevendido ({rsi['valor']:.0f})")
        
        # Peso: Z-score
        zscore = indicadores.get("zscore", {})
        if zscore.get("extremo"):
            peso = self.weight_manager.get_peso(tipo_evento, "zscore")
            if zscore["valor"] > 0:
                score -= 0.25 * peso
                motivos.append(f"Z-score alto ({zscore['valor']:.2f})")
            else:
                score += 0.25 * peso
                motivos.append(f"Z-score baixo ({zscore['valor']:.2f})")
        
        # Peso: Distribuição
        dist = indicadores.get("distribuicao", {})
        if dist:
            peso = self.weight_manager.get_peso(tipo_evento, "distribuicao")
            mais_de = dist.get("MAIS_DE", 0.5)
            ate = dist.get("ATE", 0.5)
            
            # Mean reversion: se muito desbalanceado, esperar reversão
            if mais_de > 0.65:
                score -= 0.2 * peso
                motivos.append(f"Distribuição favorece ATE (MAIS_DE em {mais_de:.0%})")
            elif ate > 0.65:
                score += 0.2 * peso
                motivos.append(f"Distribuição favorece MAIS_DE (ATE em {ate:.0%})")
        
        # Normalizar score
        score = max(-1.0, min(1.0, score))
        
        # Determinar sinal
        if tipo_evento in ("rua", "rodovia"):
            if score > 0.15:
                sinal = "MAIS_DE"
            elif score < -0.15:
                sinal = "ATE"
            else:
                sinal = "NEUTRO"
        else:  # bitcoin
            if score > 0.15:
                sinal = "SOBE"
            elif score < -0.15:
                sinal = "DESCE"
            else:
                sinal = "NEUTRO"
        
        motivo = " | ".join(motivos) if motivos else "Análise combinada dos indicadores"
        
        return score, sinal, motivo
    
    def _calcular_confianca_bruta(self, indicadores: Dict[str, Any]) -> float:
        """Calcula confiança bruta baseada nos indicadores."""
        confianca = 0.5  # Base
        
        # Streak aumenta confiança
        streak = indicadores.get("streak", {})
        if streak.get("detectado"):
            confianca += 0.1 * min(streak.get("tamanho", 0), 5) / 5
        
        # RSI extremo aumenta confiança
        rsi = indicadores.get("rsi", {})
        if rsi.get("sobrecomprado") or rsi.get("sobrevendido"):
            confianca += 0.1
        
        # Z-score extremo aumenta confiança
        zscore = indicadores.get("zscore", {})
        if zscore.get("extremo"):
            confianca += 0.1
        
        # Limitar
        return min(0.9, max(0.3, confianca))
    
    async def registrar_resultado(
        self,
        tipo_evento: str,
        local: str,
        previsao: Prediction,
        resultado_real: str,
        timestamp: Optional[datetime] = None,
    ):
        """
        Registra resultado e atualiza aprendizado.
        
        Esta é a função crucial que faz o sistema aprender!
        """
        acertou = previsao.sinal == resultado_real
        
        # Atualizar calibração de confiança
        self.confidence_calibrator.registrar_resultado(
            tipo_evento, previsao.confianca, acertou
        )
        
        # Atualizar estatísticas dos indicadores; aplicar peso só se auto_apply estiver ligado.
        for ind_nome in previsao.indicadores.keys():
            if self.auto_apply_weights:
                self.weight_manager.atualizar_peso(tipo_evento, ind_nome, acertou)
            else:
                self.weight_manager.registrar_feedback_sem_ajuste(tipo_evento, ind_nome, acertou)
        
        # Atualizar padrão do contexto
        contexto = self.context_analyzer.extrair_contexto(tipo_evento, local, timestamp)
        key = contexto.to_key()
        
        if key not in self._pattern_cache:
            self._pattern_cache[key] = PatternStats()
        
        self._pattern_cache[key].add_resultado(acertou)
        
        # Persistir no banco
        await self._persistir_aprendizado(tipo_evento)
        
        logger.info(
            f"Resultado registrado: {tipo_evento} | "
            f"Previsto: {previsao.sinal} | Real: {resultado_real} | "
            f"{'✓ ACERTO' if acertou else '✗ ERRO'} | "
            f"pesos={'auto' if self.auto_apply_weights else 'manual'}"
        )

    def gerar_sugestoes_ajuste(
        self,
        tipo_evento: str,
        *,
        min_amostras: int = 5,
    ) -> dict[str, Any]:
        """Gera sugestão de ajuste de pesos para o tipo, sem aplicar."""
        tipo = (tipo_evento or "").strip().lower()
        min_req = max(1, int(min_amostras))
        sugestoes: list[dict[str, Any]] = []
        abaixo_min: list[dict[str, Any]] = []
        stats_map = self.weight_manager._stats.get(tipo, {})
        for ind, stats in stats_map.items():
            if stats.total < min_req:
                abaixo_min.append(
                    {
                        "indicador": ind,
                        "total": int(stats.total),
                        "acertos": int(stats.acertos),
                        "erros": int(stats.erros),
                        "faltam": int(max(0, min_req - int(stats.total))),
                    }
                )
                continue
            atual = float(self.weight_manager.get_peso(tipo, ind))
            sugerido = float(self.weight_manager.sugerir_peso(tipo, ind))
            delta = sugerido - atual
            sugestoes.append(
                {
                    "indicador": ind,
                    "peso_atual": round(atual, 4),
                    "peso_sugerido": round(sugerido, 4),
                    "delta": round(delta, 4),
                    "acertos": int(stats.acertos),
                    "erros": int(stats.erros),
                    "total": int(stats.total),
                    "taxa": round(float(stats.taxa_acerto), 4),
                }
            )
        sugestoes.sort(key=lambda x: (-abs(float(x["delta"])), -int(x["total"]), x["indicador"]))
        abaixo_min.sort(key=lambda x: (-int(x["total"]), x["indicador"]))
        total_indicadores = len(stats_map)
        elegiveis = len(sugestoes)
        return {
            "ok": True,
            "tipo_evento": tipo,
            "auto_apply": bool(self.auto_apply_weights),
            "min_amostras": min_req,
            "diagnostico": {
                "total_indicadores": total_indicadores,
                "elegiveis": elegiveis,
                "abaixo_minimo": int(max(0, total_indicadores - elegiveis)),
                "top_abaixo_minimo": abaixo_min[:8],
            },
            "itens": sugestoes,
        }

    async def aplicar_sugestoes_ajuste(
        self,
        tipo_evento: str,
        *,
        min_amostras: int = 5,
    ) -> dict[str, Any]:
        """Aplica as sugestões geradas e persiste no banco."""
        sug = self.gerar_sugestoes_ajuste(tipo_evento, min_amostras=min_amostras)
        tipo = sug["tipo_evento"]
        aplicados = 0
        for it in sug["itens"]:
            ind = str(it["indicador"])
            self.weight_manager._pesos[tipo][ind] = float(it["peso_sugerido"])
            st = self.weight_manager._stats[tipo][ind]
            st.peso_ajustado = float(it["peso_sugerido"])
            aplicados += 1
        await self._persistir_aprendizado(tipo)
        return {
            "ok": True,
            "tipo_evento": tipo,
            "aplicados": aplicados,
            "min_amostras": int(min_amostras),
            "auto_apply": bool(self.auto_apply_weights),
        }
    
    async def _persistir_aprendizado(self, tipo_evento: str):
        """Persiste pesos e estatísticas no banco."""
        async with aiosqlite.connect(self.db_path) as conn:
            # Salvar pesos
            for ind, peso in self.weight_manager._pesos[tipo_evento].items():
                stats = self.weight_manager._stats[tipo_evento][ind]
                nome = f"{tipo_evento}:{ind}"
                
                await conn.execute("""
                    INSERT OR REPLACE INTO pesos_estrategias
                    (estrategia, peso, acertos, erros, atualizado_em)
                    VALUES (?, ?, ?, ?, datetime('now'))
                """, (nome, peso, stats.acertos, stats.erros))
            
            await conn.commit()
    
    def get_estatisticas(self, tipo_evento: str) -> Dict[str, Any]:
        """Retorna estatísticas do aprendizado."""
        return {
            "pesos": dict(self.weight_manager._pesos.get(tipo_evento, {})),
            "stats_indicadores": {
                k: {
                    "acertos": v.acertos,
                    "erros": v.erros,
                    "taxa": v.taxa_acerto,
                    "peso": v.peso_ajustado,
                }
                for k, v in self.weight_manager._stats.get(tipo_evento, {}).items()
            },
            "padroes_contexto": len([
                k for k in self._pattern_cache.keys()
                if k.startswith(tipo_evento)
            ]),
            "historico_tamanho": len(self._historico_resultados.get(tipo_evento, [])),
            "modo_ajuste": "automatico" if self.auto_apply_weights else "manual",
        }


# ══════════════════════════════════════════════════════════════════════════════
# INSTÂNCIA GLOBAL
# ══════════════════════════════════════════════════════════════════════════════

_engine: Optional[IntelligentLearningEngine] = None


async def get_engine(db_path: Optional[str] = None) -> IntelligentLearningEngine:
    """Obtém ou cria instância do motor de aprendizado."""
    global _engine
    
    if _engine is None:
        if db_path is None:
            from database import DB_PATH
            db_path = DB_PATH
        
        _engine = IntelligentLearningEngine(db_path)
        await _engine.inicializar()
    
    return _engine


async def gerar_previsao(
    tipo_evento: str,
    local: str = "",
    valores_recentes: Optional[List[float]] = None,
    limiar: Optional[int] = None,
) -> Prediction:
    """Função de conveniência para gerar previsão."""
    engine = await get_engine()
    return await engine.gerar_previsao(tipo_evento, local, valores_recentes, limiar)


async def registrar_resultado(
    tipo_evento: str,
    local: str,
    previsao: Prediction,
    resultado_real: str,
):
    """Função de conveniência para registrar resultado."""
    engine = await get_engine()
    await engine.registrar_resultado(tipo_evento, local, previsao, resultado_real)
