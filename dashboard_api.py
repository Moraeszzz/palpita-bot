"""
dashboard_api.py — Backend FastAPI para o dashboard visual.
Roda em paralelo ao bot Telegram na porta 8080.

Endpoints:
  GET  /api/status          — status geral do sistema (inclui IA local: online, modelo, auto-início)
  GET  /api/metricas        — métricas de desempenho por tipo
  GET  /api/operacoes       — histórico de operações
  GET  /api/features        — features agregadas por tipo
  GET  /api/historico-predicoes — resumo + linhas CERTO/ERRADO por tipo de evento
  GET  /api/pesos           — pesos internos (aprendizado)
  GET  /api/config          — configurações globais padrão
  POST /api/config          — atualiza configuração global padrão
  GET|POST|DELETE /api/config/credenciais — pk_/sk_ criptografados (aba Configuração)
  POST /api/simular         — executa simulação com banca e % definidos
  POST /api/simulacao/live/iniciar — inicia análise em tempo real (API real, banca virtual)
  POST /api/simulacao/live/parar   — para o monitoramento
  GET  /api/simulacao/live/estado  — estado atual + feed
  POST /api/auto-trade/iniciar | parar | opcoes — trading real (exclui simulação ao vivo)
  GET  /api/auto-trade/estado
  GET  /api/registros-rodadas — abertura/fechamento esperado vs resultado (BTC / Rua / Rodovia)
  GET  /api/coleta/ultimos — últimos ticks do histórico (coleta automática)
  GET  /                    — redireciona para /eventos
  GET  /eventos | /dados | /configuracoes | /simulacao — hub (cartões / banco / config / laboratório offline)
  POST /api/simulacao/lab/executar — simula hiperparâmetros no histórico + relatório IA (não altera produção)
  GET  /api/prediction-optimizer/resumo — métricas de análise resolvida (só leitura)
  POST /api/prediction-optimizer/executar — ciclo completo: agregados, hub, pesos hub:*, lab opcional
  GET|POST /api/hub/*       — eventos Rua / Bitcoin / Rodovia (banco vetorial); POST …/configuracoes/verificar-consistencia
  GET  /api/hub/palpita/snapshot — mercados + orderbook (API pública Palpita)
  GET  /api/hub/resultados/rodadas — histórico SQLite (rodadas RESOLVED gravadas pelo watcher)
  GET  /api/hub/rua/probabilidade-proximo — probabilidade Mais de / Até + fatores FR/PT (IA local + histórico; cache opcional)
"""

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Optional

import aiohttp

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)

import config as _app_config

_app_config.load_config(os.path.join(_ROOT, ".env"))
os.environ.setdefault("BOT_TOKEN", "dashboard")

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.staticfiles import StaticFiles
from pydantic import BaseModel, Field, validator

import aiosqlite
import numpy as np

import database as db
from security import decrypt, encrypt
from utils.validators import validate_api_key, validate_secret_key
import backtest as bt
import simulator as sim
import live_simulation as live_sim
import auto_trade_service as auto_trade
import market_collector as market_collector
import palpita_resultados_watcher as palpita_resultados_watcher
import watch_valuefinal_event as valuefinal_daemon
import simulation_lab as sim_lab
import prediction_optimizer as pred_optimizer
from market_allowlist import get_allowed_market_ids, get_blocked_market_ids
from hub_routes import router as hub_router
from simulation_simple import router as simulation_smart_router
import local_ai_server

logger = logging.getLogger(__name__)

_collector_bg_task: Optional[asyncio.Task] = None
_palpita_resultados_task: Optional[asyncio.Task] = None
_valuefinal_daemon_task: Optional[asyncio.Task] = None


async def _try_start_live_monitor(*, delay_sec: float = 0.0) -> None:
    """Liga o monitor ao vivo quando há chaves (sem duplicar se já ativo ou AUTO-TRADE)."""
    if delay_sec > 0:
        await asyncio.sleep(delay_sec)
    try:
        if os.environ.get("AUTO_LIVE_SIM", "1").lower() in ("0", "false", "no"):
            return
        if auto_trade.is_active() or live_sim.is_monitoring_active():
            return
        ak, sk = await _resolve_previsao_keys()
        if not ak or not sk:
            return
        r = await live_sim.iniciar(
            1000.0,
            2.0,
            2.0,
            2.0,
            ["rodovia", "rua", "bitcoin"],
            ak,
            sk,
        )
        if r.get("ok"):
            logger.info("Análise em tempo real ativa (automática).")
        else:
            logger.debug("Monitor ao vivo: %s", r.get("mensagem"))
    except Exception:
        logger.exception("_try_start_live_monitor")


async def _resolve_previsao_keys(
    api_key: Optional[str] = None,
    secret_key: Optional[str] = None,
) -> tuple[str, str]:
    """
    Ordem: corpo da requisição → variáveis de ambiente → chaves salvas na aba Configuração (SQLite).
    """
    ak = (api_key or "").strip() or (os.environ.get("PREVISAO_API_KEY") or "").strip()
    sk = (secret_key or "").strip() or (os.environ.get("PREVISAO_SECRET_KEY") or "").strip()
    if ak and sk:
        return ak, sk
    u = await db.get_usuario(db.DASHBOARD_CONFIG_TELEGRAM_ID)
    if u and u.get("api_key_enc") and u.get("secret_key_enc"):
        try:
            ak2 = decrypt(u["api_key_enc"]).strip()
            sk2 = decrypt(u["secret_key_enc"]).strip()
            if ak2 and sk2:
                return ak2, sk2
        except Exception:
            logger.debug("Chaves da config do dashboard ilegíveis", exc_info=True)
    return "", ""

app = FastAPI(title="Previsao.io Bot Dashboard", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(hub_router)
app.include_router(simulation_smart_router)

_static_dir = os.path.join(_ROOT, "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")

# ─────────────────────────────────────────────────────────────────────────────
# MODELOS
# ─────────────────────────────────────────────────────────────────────────────

class ConfigUpdate(BaseModel):
    pct_banca_por_operacao: float = Field(None, ge=0.1, le=100.0)
    tipos_habilitados: list[str] = None


class DashboardCredenciaisBody(BaseModel):
    api_key: str
    secret_key: str


class SimularParams(BaseModel):
    banca: float = Field(..., ge=10, le=1_000_000, description="Valor inicial da banca em BRL")
    pct_rodovia: float = Field(2.0, ge=0.1, le=10.0, description="% da banca por operação de rodovia")
    pct_rua: float = Field(2.0, ge=0.1, le=10.0, description="% da banca por operação de rua")
    pct_bitcoin: float = Field(2.0, ge=0.1, le=10.0, description="% da banca por operação de bitcoin")
    score_minimo: float = Field(65.0, ge=30, le=99)
    dias: int = Field(30, ge=1, le=30)
    tipos: list[str] = Field(["rodovia", "rua", "bitcoin"])

    @validator("pct_rodovia", "pct_rua", "pct_bitcoin")
    def max_10_pct(cls, v):
        if v > 10.0:
            raise ValueError("Máximo 10% da banca por operação (gestão de risco obrigatória)")
        return v


class LiveSimStartParams(BaseModel):
    banca: float = Field(..., ge=10, le=1_000_000)
    pct_rodovia: float = Field(2.0, ge=0.1, le=10.0)
    pct_rua: float = Field(2.0, ge=0.1, le=10.0)
    pct_bitcoin: float = Field(2.0, ge=0.1, le=10.0)
    tipos: list[str] = Field(["rodovia", "rua", "bitcoin"])
    api_key: Optional[str] = None
    secret_key: Optional[str] = None

    @validator("pct_rodovia", "pct_rua", "pct_bitcoin")
    def max_10_pct(cls, v):
        if v > 10.0:
            raise ValueError("Máximo 10% da banca por operação")
        return v


class AutoTradeStartParams(BaseModel):
    pct_rodovia: float = Field(2.5, ge=0.1, le=10.0)
    pct_rua: float = Field(2.5, ge=0.1, le=10.0)
    pct_bitcoin: float = Field(2.5, ge=0.1, le=10.0)
    bitcoin: bool = True
    rodovia: bool = True
    rua: bool = True
    api_key: Optional[str] = None
    secret_key: Optional[str] = None

    @validator("pct_rodovia", "pct_rua", "pct_bitcoin")
    def max_10_pct(cls, v):
        if v > 10.0:
            raise ValueError("Máximo 10% da banca por operação")
        return v


class AutoTradeOpcoesParams(BaseModel):
    bitcoin: Optional[bool] = None
    rodovia: Optional[bool] = None
    rua: Optional[bool] = None
    pct_rodovia: Optional[float] = Field(None, ge=0.1, le=10.0)
    pct_rua: Optional[float] = Field(None, ge=0.1, le=10.0)
    pct_bitcoin: Optional[float] = Field(None, ge=0.1, le=10.0)


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    global _collector_bg_task
    os.makedirs("data", exist_ok=True)
    await db.init_db()
    await sim.popular_se_vazio()
    logger.info(
        "Dashboard API iniciada — simulação ao vivo: "
        "GET /api/live/estado | POST /api/live/iniciar | POST /api/live/parar"
    )
    # Coletor contínuo só aqui se o bot Telegram não estiver no mesmo processo (evita duplicar chamadas à API).
    if os.environ.get("PREVISAO_BOT_COLLECTOR") != "1":
        if os.environ.get("DISABLE_MARKET_COLLECTOR", "").lower() not in ("1", "true", "yes"):
            _collector_bg_task = asyncio.create_task(market_collector.collector_background_loop())
            os.environ["LIVE_SIM_SKIP_DB_INSERTS"] = "1"
            logger.info(
                "Coletor de mercado ativo neste processo (a cada %ss). "
                "Monitor ao vivo não duplica gravacao no SQLite (LIVE_SIM_SKIP_DB_INSERTS).",
                market_collector.COLLECTOR_INTERVAL_SEC,
            )

    asyncio.create_task(_try_start_live_monitor(delay_sec=2.0))

    global _palpita_resultados_task
    if os.environ.get("DISABLE_PALPITA_RESULTADOS_WATCHER", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        _palpita_resultados_task = asyncio.create_task(
            palpita_resultados_watcher.watcher_background_loop()
        )
        logger.info(
            "Watcher Palpita resultados ativo (intervalo %ss).",
            palpita_resultados_watcher.INTERVAL_SEC,
        )

    global _valuefinal_daemon_task
    if os.environ.get("DISABLE_VALUEFINAL_DAEMON", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        _valuefinal_daemon_task = asyncio.create_task(
            valuefinal_daemon.watch_daemon_forever()
        )
        logger.info("Daemon valueFinal ativo (OPEN→RESOLVED→valueFinal para rua/bitcoin/rodovia).")


@app.on_event("shutdown")
async def shutdown():
    global _collector_bg_task, _palpita_resultados_task, _valuefinal_daemon_task
    t = _collector_bg_task
    _collector_bg_task = None
    if t:
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass
    t2 = _palpita_resultados_task
    _palpita_resultados_task = None
    if t2:
        t2.cancel()
        try:
            await t2
        except asyncio.CancelledError:
            pass
    t3 = _valuefinal_daemon_task
    _valuefinal_daemon_task = None
    if t3:
        t3.cancel()
        try:
            await t3
        except asyncio.CancelledError:
            pass
    await market_collector.shutdown_collector()
    await auto_trade.parar()
    await live_sim.parar()


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS DE DADOS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    async with aiosqlite.connect(db.DB_PATH) as conn:
        cur = await conn.execute("SELECT COUNT(*) FROM historico_eventos")
        (n_eventos,) = await cur.fetchone()
        cur = await conn.execute("SELECT COUNT(*) FROM features_agregadas WHERE total_amostras > 0")
        (n_features,) = await cur.fetchone()
        cur = await conn.execute("SELECT COUNT(*) FROM usuarios WHERE ativo = 1")
        (usuarios_ativos,) = await cur.fetchone()
        cur = await conn.execute("""
            SELECT COUNT(*),
                   SUM(CASE WHEN resultado='WIN' THEN 1 ELSE 0 END),
                   SUM(lucro)
            FROM operacoes WHERE resultado IS NOT NULL
        """)
        row = await cur.fetchone()
        total_ops, wins, lucro_total = row
        total_ops = total_ops or 0
        wins = wins or 0
        lucro_total = lucro_total or 0.0

    taxa = round(wins / total_ops * 100, 2) if total_ops > 0 else 0.0
    coletor_stats = market_collector.get_stats()
    return {
        "status": "online",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "coletor_mercado": {
            "ativo_no_processo_bot": os.environ.get("PREVISAO_BOT_COLLECTOR") == "1",
            "ativo_no_processo_dashboard": _collector_bg_task is not None
            and not _collector_bg_task.done(),
            "intervalo_segundos": market_collector.COLLECTOR_INTERVAL_SEC,
            "mercados_allowlist": sorted(get_allowed_market_ids()),
            "mercados_bloqueados": sorted(get_blocked_market_ids()),
            **coletor_stats,
        },
        "dashboard_api": {
            "origem": "previsao_bot (FastAPI local — não é app.previsao.io)",
            "live_sim_estado": "/api/live/estado",
            "live_sim_iniciar": "POST /api/live/iniciar",
            "live_sim_parar": "POST /api/live/parar",
        },
        "eventos_historico": n_eventos,
        "features_calculadas": n_features,
        "usuarios_ativos": usuarios_ativos,
        "total_operacoes": total_ops,
        "taxa_acerto": taxa,
        "lucro_total": round(lucro_total, 4),
        "local_ai": local_ai_server.get_local_ai_status_for_api(),
    }


@app.get("/api/historico-predicoes")
async def get_historico_predicoes(tipo: str = None, limite: int = 80):
    """
    Histórico persistido por tipo de evento (bitcoin / rodovia / rua): dados do mercado na resolução
    e se a escolha do bot foi CERTO ou ERRADO (vencedor na API ou proxy WIN/LOSS).
    """
    limite = max(10, min(limite, 500))
    resumo = await db.stats_historico_predicoes_por_tipo()
    itens = await db.listar_historico_predicoes_tipo(tipo_evento=tipo, limite=limite)
    for row in itens:
        if row.get("metadata"):
            try:
                row["metadata"] = json.loads(row["metadata"])
            except Exception:
                pass
    return {"resumo_por_tipo": resumo, "itens": itens}


@app.get("/api/registros-rodadas")
async def get_registros_rodadas(tipo: str = None, limite: int = 150):
    """
    Registro global de rodadas (coletor + resolução): na abertura da janela de apostas
    grava o que o modelo esperava; no fechamento, o resultado oficial e CERTO/ERRADO.
    """
    limite = max(10, min(limite, 500))
    registros = await db.listar_registro_rodada_eventos(tipo_evento=tipo, limite=limite)
    return {"registros": registros}


@app.get("/api/coleta/ultimos")
async def coleta_ultimos(limite: int = 80):
    """Últimos preços gravados automaticamente (allowlist), por tipo e chave de local."""
    limite = max(10, min(limite, 200))
    rows = await db.listar_ultimos_eventos_globais(limite=limite)
    for row in rows:
        m = row.get("metadata")
        if isinstance(m, str):
            try:
                row["metadata"] = json.loads(m)
            except Exception:
                row["metadata"] = {}
        mt = row["metadata"] if isinstance(row.get("metadata"), dict) else {}
        row["titulo_mercado"] = (mt.get("titulo") or "")[:160]
    return {"eventos": rows}


@app.get("/api/metricas")
async def get_metricas():
    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        # Por tipo de evento
        cur = await conn.execute("""
            SELECT evento,
                   COUNT(*) as total,
                   SUM(CASE WHEN resultado='WIN' THEN 1 ELSE 0 END) as wins,
                   SUM(CASE WHEN resultado='LOSS' THEN 1 ELSE 0 END) as losses,
                   ROUND(SUM(lucro), 4) as lucro,
                   ROUND(AVG(score), 2) as score_medio,
                   ROUND(AVG(CASE WHEN resultado='WIN' THEN lucro END), 4) as lucro_medio_win,
                   ROUND(AVG(CASE WHEN resultado='LOSS' THEN lucro END), 4) as lucro_medio_loss
            FROM operacoes
            WHERE resultado IS NOT NULL
            GROUP BY evento
        """)
        por_tipo = [dict(r) for r in await cur.fetchall()]

        # Série temporal de lucro acumulado (últimos 30 dias)
        cur = await conn.execute("""
            SELECT DATE(criado_em) as dia,
                   SUM(lucro) as lucro_dia,
                   COUNT(*) as ops_dia,
                   SUM(CASE WHEN resultado='WIN' THEN 1 ELSE 0 END) as wins_dia
            FROM operacoes
            WHERE resultado IS NOT NULL
              AND criado_em >= datetime('now', '-30 days')
            GROUP BY DATE(criado_em)
            ORDER BY dia
        """)
        serie_diaria = [dict(r) for r in await cur.fetchall()]

        # Score distribution
        cur = await conn.execute("""
            SELECT
                CASE
                    WHEN score < 65 THEN '<65'
                    WHEN score < 70 THEN '65-70'
                    WHEN score < 75 THEN '70-75'
                    WHEN score < 80 THEN '75-80'
                    ELSE '80+'
                END as faixa,
                COUNT(*) as total,
                SUM(CASE WHEN resultado='WIN' THEN 1 ELSE 0 END) as wins
            FROM operacoes
            WHERE resultado IS NOT NULL
            GROUP BY faixa
            ORDER BY faixa
        """)
        dist_score = [dict(r) for r in await cur.fetchall()]

    return {
        "por_tipo": por_tipo,
        "serie_diaria": serie_diaria,
        "distribuicao_score": dist_score,
    }


@app.get("/api/operacoes")
async def get_operacoes(limite: int = 50, tipo: str = None):
    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        where = "WHERE 1=1"
        params = []
        if tipo:
            where += " AND evento = ?"
            params.append(tipo)
        cur = await conn.execute(f"""
            SELECT o.*, u.username
            FROM operacoes o
            LEFT JOIN usuarios u ON o.user_id = u.id
            {where}
            ORDER BY o.criado_em DESC
            LIMIT ?
        """, params + [limite])
        ops = [dict(r) for r in await cur.fetchall()]
    return {"operacoes": ops, "total": len(ops)}


@app.get("/api/features")
async def get_features(tipo: str = None, limit: int = 100):
    features = await db.listar_features(tipo)
    # Ordena por confiança desc, retorna top N
    features.sort(key=lambda x: x.get("confianca", 0), reverse=True)
    return {
        "features": features[:limit],
        "total": len(features),
        "por_tipo": {
            t: sum(1 for f in features if f["tipo_evento"] == t)
            for t in ["rodovia", "rua", "bitcoin"]
        },
    }


@app.get("/api/pesos")
async def get_pesos():
    pesos = await db.get_pesos()
    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute("SELECT estrategia, peso, acertos, erros FROM pesos_estrategias ORDER BY peso DESC")
        rows = [dict(r) for r in await cur.fetchall()]
    return {"pesos": rows}


@app.get("/api/config")
async def get_config():
    from trading_engine import DEFAULT_CONFIG
    return {"config": DEFAULT_CONFIG}


@app.post("/api/config")
async def update_config(body: ConfigUpdate):
    from trading_engine import DEFAULT_CONFIG
    updates = {k: v for k, v in body.dict().items() if v is not None}
    if not updates:
        raise HTTPException(400, "Nenhum campo fornecido")
    DEFAULT_CONFIG.update(updates)
    return {"ok": True, "config": DEFAULT_CONFIG}


@app.get("/api/config/credenciais")
async def get_config_credenciais():
    """Indica se há pk_/sk_ salvos (sem devolver segredos)."""
    u = await db.get_usuario(db.DASHBOARD_CONFIG_TELEGRAM_ID)
    if not u or not u.get("api_key_enc") or not u.get("secret_key_enc"):
        return {"configurado": False, "api_key_suffix": None, "secret_configurado": False}
    try:
        pk = decrypt(u["api_key_enc"])
        suf = pk[-4:] if len(pk) >= 4 else "****"
    except Exception:
        suf = "****"
    return {"configurado": True, "api_key_suffix": suf, "secret_configurado": True}


@app.post("/api/config/credenciais")
async def post_config_credenciais(body: DashboardCredenciaisBody):
    ak = (body.api_key or "").strip()
    sk = (body.secret_key or "").strip()
    ok, msg = validate_api_key(ak)
    if not ok:
        raise HTTPException(400, msg)
    ok2, msg2 = validate_secret_key(sk)
    if not ok2:
        raise HTTPException(400, msg2)
    await db.upsert_usuario(db.DASHBOARD_CONFIG_TELEGRAM_ID, "dashboard_config")
    await db.salvar_credenciais(db.DASHBOARD_CONFIG_TELEGRAM_ID, encrypt(ak), encrypt(sk))
    suf = ak[-4:] if len(ak) >= 4 else "****"
    asyncio.create_task(_try_start_live_monitor(delay_sec=0.5))
    return {"ok": True, "mensagem": "Chaves salvas com criptografia no banco local.", "api_key_suffix": suf}


@app.delete("/api/config/credenciais")
async def delete_config_credenciais():
    await db.upsert_usuario(db.DASHBOARD_CONFIG_TELEGRAM_ID, "dashboard_config")
    await db.limpar_credenciais_usuario(db.DASHBOARD_CONFIG_TELEGRAM_ID)
    return {"ok": True, "mensagem": "Chaves removidas do banco local."}


# ─────────────────────────────────────────────────────────────────────────────
# SIMULAÇÃO
# ─────────────────────────────────────────────────────────────────────────────


@app.post("/api/simulacao/lab/executar")
async def simulacao_lab_executar(
    limite_por_tipo: int = 350,
    mercado: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    modo_rapido: bool = False,
    relatorio_ia: bool = False,
    min_entradas: int = 8,
):
    """
    Laboratório OFFLINE: testa combinações de parâmetros (estilo .env) sobre histórico resolvido.
    Não grava preferências, não altera .env nem o comportamento em produção.
    Opcionalmente pede relatório narrativo à IA local (servidor próprio).

    `mercado`: opcional — `rua`, `rodovia` ou `bitcoin` para simular só esse tipo;
    omitir ou `todos` mantém os três.
    """
    lim = max(50, min(800, int(limite_por_tipo)))
    m = (mercado or "").strip() or None
    return await sim_lab.executar_laboratorio(
        limite_por_tipo=lim,
        com_relatorio_ia=bool(relatorio_ia),
        mercado=m,
        start_date=(start_date or "").strip() or None,
        end_date=(end_date or "").strip() or None,
        modo_rapido=bool(modo_rapido),
        min_entradas=max(1, min(500, int(min_entradas or 8))),
    )


@app.get("/api/prediction-optimizer/resumo")
async def prediction_optimizer_resumo():
    """
    Lê histórico de análises resolvidas (CERTO/ERRADO) e devolve taxas por mercado,
    melhor chave de estratégia (payload) e indicadores mais frequentes em acertos — sem gravar nada.
    """
    return await pred_optimizer.resumo_leitura_rapida()


@app.post("/api/prediction-optimizer/executar")
async def prediction_optimizer_executar(
    limite_por_tipo: int = 400,
    min_amostras_estrategia: int = 5,
    aplicar_hub_preferencia: bool = True,
    aplicar_pesos_hub: bool = True,
    persistir_dimensoes: bool = True,
    sincronizar_learning_opt: bool = True,
    rodar_backtest_lab: bool = True,
    lab_modo_rapido: bool = True,
):
    """
    Otimização adaptativa: persiste `optimizer_dimensao_stats`, chaves `opt_analise|*` em
    `learning_grupo_stats`, atualiza `hub_preferencia_estrategia` e pesos `hub:{mercado}:*`
    em `pesos_estrategias`. Opcionalmente executa o laboratório offline (mesmo motor do /simulacao/lab).

    `historico_predicoes_tipo` continua exclusivo de operações (operacao_id); métricas de análise
    estão nas tabelas *_analise_previsao e optimizer_dimensao_stats.
    """
    lim = max(50, min(2000, int(limite_por_tipo)))
    return await pred_optimizer.executar_ciclo_otimizacao(
        limite_por_tipo=lim,
        min_amostras_estrategia=max(3, min(50, int(min_amostras_estrategia))),
        aplicar_hub_preferencia=bool(aplicar_hub_preferencia),
        aplicar_pesos_hub=bool(aplicar_pesos_hub),
        persistir_dimensoes=bool(persistir_dimensoes),
        sincronizar_learning_opt=bool(sincronizar_learning_opt),
        rodar_backtest_lab=bool(rodar_backtest_lab),
        lab_modo_rapido=bool(lab_modo_rapido),
    )


@app.post("/api/simular")
async def simular(params: SimularParams):
    """
    Simula operações com a banca e % definidos pelo usuário.

    Regra de ouro: NUNCA aposta mais de 10% da banca por operação.
    Se o usuário tentar configurar > 10%, a API rejeita (validator no modelo).
    """
    # Garante limite de 10% hard (dupla proteção)
    pct_map = {
        "rodovia": min(params.pct_rodovia, 10.0),
        "rua":     min(params.pct_rua,     10.0),
        "bitcoin": min(params.pct_bitcoin, 10.0),
    }

    # Carrega features e pesos do banco
    features_list = await db.listar_features()
    feat_cache = {f["grupo_key"]: f for f in features_list}
    pesos = await db.get_pesos()

    # Busca eventos históricos para simular
    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        tipos_sql = ",".join(f"'{t}'" for t in params.tipos)
        cur = await conn.execute(f"""
            SELECT tipo_evento, local, dia_semana, hora, minuto, timestamp, valor
            FROM historico_eventos
            WHERE timestamp >= datetime('now', '-{params.dias} days')
              AND tipo_evento IN ({tipos_sql})
              AND valor IS NOT NULL
            ORDER BY tipo_evento, local, dia_semana, hora, timestamp
        """)
        all_rows = await cur.fetchall()

    if not all_rows:
        raise HTTPException(400, "Sem dados históricos. Execute o bot primeiro.")

    # Agrupa por (tipo, local)
    grupos: dict[str, list] = {}
    for r in all_rows:
        chave = f"{r['tipo_evento']}:{r['local']}"
        grupos.setdefault(chave, []).append(r)

    # Simulação com gestão de banca
    banca = params.banca
    banca_inicial = params.banca
    banca_historico = [banca]
    ops_simuladas = []
    wins = losses = 0
    lucro_total = 0.0
    max_banca = banca
    min_banca = banca
    ops_por_tipo: dict[str, dict] = {t: {"total": 0, "wins": 0, "lucro": 0.0} for t in params.tipos}

    MAX_OPS = 5000

    for chave, eventos in grupos.items():
        tipo, local = chave.split(":", 1)
        if tipo not in params.tipos:
            continue
        janela = []
        min_janela = 15 if tipo == "bitcoin" else 5

        for idx, ev in enumerate(eventos[:-1]):
            janela.append(float(ev["valor"]))
            if len(janela) > 20:
                janela = janela[-20:]
            if len(janela) < min_janela:
                continue

            try:
                ts = datetime.fromisoformat(ev["timestamp"].replace("Z", "+00:00"))
            except Exception:
                continue

            score, decisao = await bt._score_rapido(
                tipo, local, ts.weekday(), ts.hour, ts.minute,
                float(ev["valor"]), janela, pesos, feat_cache,
            )

            if score < params.score_minimo or decisao == "HOLD":
                continue

            # Calcula valor da operação com HARD CAP de 10%
            pct = pct_map[tipo] / 100.0
            valor_op = banca * pct
            valor_op = min(valor_op, banca * 0.10)  # NUNCA mais de 10%
            valor_op = min(valor_op, banca * 0.99)  # não pode apostar mais que tem

            if valor_op <= 0 or banca <= 0:
                break

            preco_entrada = float(ev["valor"])
            preco_saida   = float(eventos[idx + 1]["valor"])

            if decisao == "BUY":
                lucro_pct = (preco_saida - preco_entrada) / (preco_entrada + 1e-9)
            else:
                lucro_pct = (preco_entrada - preco_saida) / (preco_entrada + 1e-9)

            lucro_brl = valor_op * lucro_pct
            resultado  = "WIN" if lucro_pct > 0 else "LOSS"

            banca += lucro_brl
            banca = max(0.01, banca)
            banca_historico.append(round(banca, 4))
            max_banca = max(max_banca, banca)
            min_banca = min(min_banca, banca)
            lucro_total += lucro_brl

            if resultado == "WIN":
                wins += 1
                ops_por_tipo[tipo]["wins"] += 1
            else:
                losses += 1

            ops_por_tipo[tipo]["total"] += 1
            ops_por_tipo[tipo]["lucro"] = round(
                ops_por_tipo[tipo]["lucro"] + lucro_brl, 4
            )

            if len(ops_simuladas) < 200:
                ops_simuladas.append({
                    "tipo": tipo,
                    "decisao": decisao,
                    "score": score,
                    "valor_apostado": round(valor_op, 4),
                    "pct_banca": round(valor_op / banca_inicial * 100, 2),
                    "preco_entrada": round(preco_entrada, 4),
                    "preco_saida": round(preco_saida, 4),
                    "lucro": round(lucro_brl, 4),
                    "resultado": resultado,
                    "banca_apos": round(banca, 4),
                })

            if wins + losses >= MAX_OPS:
                break
        if wins + losses >= MAX_OPS:
            break

    total = wins + losses
    if total == 0:
        return {
            "total_operacoes": 0,
            "mensagem": "Nenhuma operação simulada. Reduza o score mínimo ou use mais tipos.",
            "banca_final": round(banca, 4),
            "banca_inicial": banca_inicial,
        }

    taxa = round(wins / total * 100, 2)

    # Calcula drawdown máximo
    arr_banca = np.array(banca_historico)
    rolling_max = np.maximum.accumulate(arr_banca)
    drawdowns = (rolling_max - arr_banca) / (rolling_max + 1e-9) * 100
    max_drawdown_pct = round(float(np.max(drawdowns)), 2)

    # ROI
    roi = round((banca - banca_inicial) / banca_inicial * 100, 2)

    # Série de banca (reduz para 200 pontos para o gráfico)
    step = max(1, len(banca_historico) // 200)
    serie_banca = [
        {"idx": i, "banca": round(banca_historico[i], 2)}
        for i in range(0, len(banca_historico), step)
    ]

    return {
        "banca_inicial":       round(banca_inicial, 4),
        "banca_final":         round(banca, 4),
        "lucro_total":         round(lucro_total, 4),
        "roi_pct":             roi,
        "total_operacoes":     total,
        "wins":                wins,
        "losses":              losses,
        "taxa_acerto":         taxa,
        "max_drawdown_pct":    max_drawdown_pct,
        "max_banca":           round(max_banca, 4),
        "min_banca":           round(min_banca, 4),
        "por_tipo":            ops_por_tipo,
        "serie_banca":         serie_banca,
        "sample_ops":          ops_simuladas[:50],
        "hard_cap_10pct":      True,
        "pct_usados":          pct_map,
    }


@app.post("/api/simulacao/live/iniciar")
async def live_iniciar(body: LiveSimStartParams):
    ak, sk = await _resolve_previsao_keys(body.api_key, body.secret_key)
    if not ak or not sk:
        raise HTTPException(
            400,
            "Informe pk_ e sk_ na simulação ao vivo, salve-as na aba Configuração, "
            "ou defina PREVISAO_API_KEY e PREVISAO_SECRET_KEY no .env do servidor.",
        )
    r = await live_sim.iniciar(
        banca=body.banca,
        pct_rodovia=body.pct_rodovia,
        pct_rua=body.pct_rua,
        pct_bitcoin=body.pct_bitcoin,
        tipos=body.tipos,
        api_key=ak,
        secret_key=sk,
    )
    if not r.get("ok"):
        raise HTTPException(400, r.get("mensagem", "Não foi possível iniciar"))
    return r


@app.post("/api/simulacao/live/parar")
async def live_parar():
    return await live_sim.parar()


@app.get("/api/simulacao/live/estado")
async def live_estado():
    return live_sim.estado_snapshot()


# Atalhos (mesmos handlers) — use estes no dashboard se o caminho longo der 404 por proxy/cache.
@app.post("/api/live/iniciar")
async def live_iniciar_short(body: LiveSimStartParams):
    return await live_iniciar(body)


@app.post("/api/live/parar")
async def live_parar_short():
    return await live_parar()


@app.get("/api/live/estado")
async def live_estado_short():
    return await live_estado()


@app.post("/api/auto-trade/iniciar")
async def auto_trade_iniciar(body: AutoTradeStartParams):
    ak, sk = await _resolve_previsao_keys(body.api_key, body.secret_key)
    if not ak or not sk:
        raise HTTPException(
            400,
            "Informe pk_ e sk_ no AUTO-TRADE, salve-as na aba Configuração, "
            "ou defina PREVISAO_API_KEY e PREVISAO_SECRET_KEY no .env.",
        )
    r = await auto_trade.iniciar(
        ak,
        sk,
        bitcoin=body.bitcoin,
        rodovia=body.rodovia,
        rua=body.rua,
        pct_bitcoin=body.pct_bitcoin,
        pct_rodovia=body.pct_rodovia,
        pct_rua=body.pct_rua,
    )
    if not r.get("ok"):
        raise HTTPException(400, r.get("mensagem", "Não foi possível iniciar"))
    return r


@app.post("/api/auto-trade/parar")
async def auto_trade_parar():
    return await auto_trade.parar()


@app.get("/api/auto-trade/estado")
async def auto_trade_estado():
    return auto_trade.estado_snapshot()


@app.post("/api/auto-trade/opcoes")
async def auto_trade_opcoes(body: AutoTradeOpcoesParams):
    r = await auto_trade.atualizar_opcoes(
        bitcoin=body.bitcoin,
        rodovia=body.rodovia,
        rua=body.rua,
        pct_bitcoin=body.pct_bitcoin,
        pct_rodovia=body.pct_rodovia,
        pct_rua=body.pct_rua,
    )
    if not r.get("ok"):
        raise HTTPException(400, r.get("mensagem", "Atualização rejeitada"))
    return r


# ─────────────────────────────────────────────────────────────────────────────
# HUB (HTML)
# ─────────────────────────────────────────────────────────────────────────────

def _read_hub_html() -> str:
    html_path = os.path.join(os.path.dirname(__file__), "hub.html")
    if os.path.exists(html_path):
        with open(html_path, encoding="utf-8") as f:
            return f.read()
    return "<h1>hub.html não encontrado</h1>"


@app.get("/")
async def hub_root_redirect():
    """Raiz do dashboard: URL canónica dos cartões Palpita é /eventos."""
    return RedirectResponse(url="/eventos", status_code=307)


@app.get("/eventos", response_class=HTMLResponse)
async def hub_eventos():
    """Cartões dos três eventos + painéis Palpita (hub.html)."""
    return _read_hub_html()


@app.get("/dados", response_class=HTMLResponse)
async def hub_dados():
    """Vista SQLite + ChromaDB (hub.html)."""
    return _read_hub_html()


@app.get("/configuracoes", response_class=HTMLResponse)
async def hub_configuracoes():
    """Aba Configurações (hub.html)."""
    return _read_hub_html()


@app.get("/simulacao", response_class=HTMLResponse)
async def hub_simulacao():
    """Aprendizagem automática por taxa de acerto (hub.html)."""
    return _read_hub_html()


@app.get("/chat")
async def hub_chat_redirect():
    """Rota antiga do Chat IA removida — redireciona para a página principal."""
    return RedirectResponse(url="/eventos", status_code=307)


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    _root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(_root)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("dashboard_api:app", host="0.0.0.0", port=8080, reload=False)
