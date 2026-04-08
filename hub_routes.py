"""
hub_routes.py — API do hub: três eventos + persistência no banco vetorial.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

import database as db
import vector_store as vs
import palpita_public as palpita
import rua_ai_probability as rua_ai_probability
import rodovia_ai_probability as rodovia_ai_probability
import bitcoin_ai_probability as bitcoin_ai_probability
import hub_consistency_ai as hub_consistency_ai

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/hub", tags=["hub"])

EVENTOS_PRINCIPAIS: list[dict[str, Any]] = [
    {
        "id": "rua",
        "titulo": "Rua",
        "duracao_label": "4 minutos e 40 segundos",
        "duracao_seg": 280,
        "pergunta": "Quantas passagens?",
    },
    {
        "id": "rodovia",
        "titulo": "Rodovia",
        "duracao_label": "5 minutos",
        "duracao_seg": 300,
        "pergunta": "Quantos carros?",
    },
    {
        "id": "bitcoin",
        "titulo": "Bitcoin",
        "duracao_label": "5 minutos",
        "duracao_seg": 300,
        "pergunta": "Sobe ou desce?",
    },
]

_TIPOS_VALIDOS = frozenset(e["id"] for e in EVENTOS_PRINCIPAIS)


class HubRegistroBody(BaseModel):
    tipo: Optional[str] = Field(None, description="rua | bitcoin | rodovia")
    mercado: Optional[str] = Field(None, description="RUA | RODOVIA | BTC")
    data: Optional[str] = Field(None, max_length=20, description="YYYY-MM-DD")
    hora: Optional[str] = Field(None, max_length=8, description="HH:MM")
    intervalo: Optional[str] = Field(None, max_length=20, description="ex.: 5min")
    valor_real: Optional[float] = Field(None)
    features: Optional[dict[str, Any]] = Field(default=None)
    texto: Optional[str] = Field(None, min_length=1, max_length=12000)
    resposta_curta: Optional[str] = Field(None, max_length=500)


def _run_sync(fn, *a, **kw):
    return asyncio.to_thread(fn, *a, **kw)


def _normalizar_tipo_registro(tipo: Optional[str], mercado: Optional[str]) -> str:
    t = (tipo or "").strip().lower()
    if t in _TIPOS_VALIDOS:
        return t
    m = (mercado or "").strip().lower()
    mapa = {
        "rua": "rua",
        "rodovia": "rodovia",
        "btc": "bitcoin",
        "bitcoin": "bitcoin",
    }
    out = mapa.get(m, "")
    if out in _TIPOS_VALIDOS:
        return out
    return ""


def _build_texto_registro(body: HubRegistroBody) -> str:
    if (body.texto or "").strip():
        return str(body.texto).strip()
    linhas: list[str] = []
    if body.mercado:
        linhas.append(f"mercado: {str(body.mercado).strip().upper()}")
    if body.data:
        linhas.append(f"data: {str(body.data).strip()}")
    if body.hora:
        linhas.append(f"hora: {str(body.hora).strip()}")
    if body.intervalo:
        linhas.append(f"intervalo: {str(body.intervalo).strip()}")
    if body.valor_real is not None:
        linhas.append(f"valor_real: {body.valor_real}")
    feat = body.features if isinstance(body.features, dict) else {}
    if feat:
        linhas.append("features:")
        for k in ("dia_semana", "clima", "evento", "fluxo_anterior"):
            if k in feat and feat.get(k) is not None:
                linhas.append(f"- {k}: {feat.get(k)}")
    return "\n".join(linhas).strip()


@router.get("/eventos")
async def hub_lista_eventos():
    """Definições dos três eventos (menu)."""
    return {"eventos": EVENTOS_PRINCIPAIS}


@router.get("/palpita/snapshot")
async def hub_palpita_snapshot(orderbook_limit: int = 12):
    """
    Lê automaticamente a API pública Palpita: GET /markets (todas as páginas),
    identifica Rua / Bitcoin / Rodovia, depois GET /markets/{id} e GET /orderbook por mercado.
    Ver: https://app.palpita.io/docs#tag/public/GET/orderbook
    """
    try:
        lim = max(1, min(int(orderbook_limit), 50))
        return await palpita.build_snapshot(EVENTOS_PRINCIPAIS, orderbook_limit=lim)
    except Exception as e:
        logger.exception("hub_palpita_snapshot")
        raise HTTPException(502, detail=f"Falha ao contactar a API Palpita: {e}") from e


@router.get("/rua/probabilidade-proximo")
async def hub_rua_probabilidade_proximo(
    limite_historico: int = 80,
    mais_de: Optional[int] = None,
    ate: Optional[int] = None,
    usar_cache: bool = True,
    refresh: bool = False,
):
    """
    Estimativa para a rodada Rua aberta («Mais de N» vs «Até N»).
    Por mercado OPEN: a análise é gerada **uma vez** à abertura e persistida em SQLite;
    pedidos seguintes devolvem a mesma análise (parâmetro `refresh` ignorado).
    """
    if (mais_de is None) ^ (ate is None):
        raise HTTPException(400, detail="Indique ambos os parâmetros mais_de e ate, ou nenhum.")
    mais_sid: Optional[int] = None
    ate_sid: Optional[int] = None
    if mais_de is not None and ate is not None:
        md, at = int(mais_de), int(ate)
        mid = None
        slug = ""
    else:
        md, at, mid, slug, mais_sid, ate_sid = await rua_ai_probability.obter_limies_mercado_rua_aberto()
        if md is None or at is None:
            raise HTTPException(
                400,
                detail="Mercado Rua OPEN não encontrado na Palpita ou limiares ilegíveis. "
                "Use ?mais_de=373&ate=373 para testar manualmente.",
            )
    if mid is not None and mais_de is None:
        persisted = await db.obter_payload_analise_rua_json(int(mid))
        if persisted:
            out = dict(persisted)
            out["mercado_contexto"] = {"market_id": mid, "slug": slug}
            out["de_cache"] = False
            out["de_persistencia"] = True
            out["analise_unica"] = True
            return out
    if (
        usar_cache
        and not refresh
        and mid is not None
        and mais_de is None
    ):
        cached = rua_ai_probability.obter_cache_probabilidade_rua(mid)
        if cached is not None:
            cached = dict(cached)
            cached["mercado_contexto"] = {"market_id": mid, "slug": slug}
            cached["de_cache"] = True
            return cached
    try:
        out = await rua_ai_probability.analisar_probabilidade_rua(
            mais_de_lim=md,
            ate_lim=at,
            limite_historico=limite_historico,
            market_id_cache=mid,
            opcao_mais_de_id=mais_sid,
            opcao_ate_id=ate_sid,
        )
    except Exception as e:
        logger.exception("hub_rua_probabilidade_proximo")
        raise HTTPException(500, detail=str(e)) from e
    out["mercado_contexto"] = (
        {"market_id": mid, "slug": slug} if mid is not None else {}
    )
    out["de_cache"] = False
    return out


@router.get("/rodovia/probabilidade-proximo")
async def hub_rodovia_probabilidade_proximo(
    limite_historico: int = 180,
    rodovia: Optional[str] = None,
    mais_de: Optional[int] = None,
    ate: Optional[int] = None,
    usar_cache: bool = True,
):
    if (mais_de is None) ^ (ate is None):
        raise HTTPException(400, detail="Indique ambos os parâmetros mais_de e ate, ou nenhum.")
    aviso_ctx: Optional[str] = None
    mais_sid: Optional[int] = None
    ate_sid: Optional[int] = None
    if mais_de is not None and ate is not None:
        md, at = int(mais_de), int(ate)
        mid = None
        slug = ""
        local = (rodovia or "").strip() or "Rodovia"
    else:
        md, at, mid, slug, mais_sid, ate_sid, local = await rodovia_ai_probability.obter_limies_mercado_rodovia_aberto(
            rodovia_local_preferida=rodovia
        )
        if md is None or at is None:
            # Fallback: se não houver OPEN para a rodovia selecionada, usa o OPEN atual
            # para não deixar o painel travado em "A carregar análise...".
            md, at, mid, slug, mais_sid, ate_sid, local = await rodovia_ai_probability.obter_limies_mercado_rodovia_aberto(
                rodovia_local_preferida=None
            )
            if md is None or at is None:
                raise HTTPException(
                    400,
                    detail="Mercado Rodovia OPEN não encontrado na Palpita neste momento.",
                )
            if rodovia:
                aviso_ctx = (
                    f"Sem mercado OPEN para «{rodovia}» agora; análise exibida para a rodovia aberta atual."
                )
    if usar_cache and mid is not None:
        cached = rodovia_ai_probability.obter_cache_probabilidade_rodovia(int(mid))
        if cached is not None:
            out = dict(cached)
            out["mercado_contexto"] = {"market_id": mid, "slug": slug}
            out["de_cache"] = True
            return out
    try:
        out = await rodovia_ai_probability.analisar_probabilidade_rodovia(
            mais_de_lim=md,
            ate_lim=at,
            rodovia_local=local or "Rodovia",
            limite_historico=limite_historico,
            market_id_cache=mid,
            opcao_mais_de_id=mais_sid,
            opcao_ate_id=ate_sid,
        )
    except Exception as e:
        logger.exception("hub_rodovia_probabilidade_proximo")
        raise HTTPException(500, detail=str(e)) from e
    out["mercado_contexto"] = {"market_id": mid, "slug": slug} if mid is not None else {}
    out["de_cache"] = False
    if aviso_ctx:
        out["aviso"] = aviso_ctx
    return out


@router.get("/bitcoin/probabilidade-proximo")
async def hub_bitcoin_probabilidade_proximo(
    limite_historico: int = 120,
    usar_cache: bool = True,
):
    """
    Estimativa Sobe vs Desce para o mercado Bitcoin OPEN, com indicadores técnicos
    a partir do histórico (SQLite). Análise persistida uma vez por mercado aberto.
    """
    mid, slug, sid_s, sid_d, lab_s, lab_d = await bitcoin_ai_probability.obter_mercado_bitcoin_aberto()
    if mid is None or sid_s is None or sid_d is None:
        raise HTTPException(
            400,
            detail="Mercado Bitcoin OPEN não encontrado na Palpita neste momento.",
        )
    persisted = await db.obter_payload_analise_bitcoin_json(int(mid))
    if persisted:
        out = dict(persisted)
        out["mercado_contexto"] = {"market_id": mid, "slug": slug}
        out["de_cache"] = False
        out["de_persistencia"] = True
        return out
    if usar_cache:
        cached = bitcoin_ai_probability.obter_cache_probabilidade_bitcoin(int(mid))
        if cached is not None:
            out = dict(cached)
            out["mercado_contexto"] = {"market_id": mid, "slug": slug}
            out["de_cache"] = True
            return out
    try:
        out = await bitcoin_ai_probability.analisar_probabilidade_bitcoin(
            rotulo_sobe=str(lab_s or "Sobe"),
            rotulo_desce=str(lab_d or "Desce"),
            limite_historico=limite_historico,
            market_id_cache=int(mid),
            opcao_sobe_id=int(sid_s),
            opcao_desce_id=int(sid_d),
        )
    except Exception as e:
        logger.exception("hub_bitcoin_probabilidade_proximo")
        raise HTTPException(500, detail=str(e)) from e
    out["mercado_contexto"] = {"market_id": mid, "slug": slug}
    out["de_cache"] = False
    return out


@router.get("/resultados/rodadas")
async def hub_listar_resultados_palpita(tipo: Optional[str] = None, limite: int = 80):
    """
    Histórico gravado automaticamente quando uma rodada RESOLVED é detetada
    (SQLite: tabela palpita_resultado_rodada).
    """
    if tipo is not None and tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido (use rua, bitcoin, rodovia ou omita)")
    lim = max(1, min(int(limite), 300))
    rows = await db.listar_palpita_resultados(tipo_evento=tipo, limite=lim)
    # /dados deve exibir histórico oficial (RESOLVED), sem ruído de snapshots OPEN.
    rows = [
        r for r in rows
        if int(r.get("resultado_selection_id") or 0) > 0
    ]
    payload: dict[str, Any] = {"itens": rows, "total": len(rows)}
    if tipo in (None, "rua"):
        payload["estatisticas_analise_rua"] = await db.estatisticas_acertos_analise_rua()
        limies = await rua_ai_probability.obter_limies_mercado_rua_aberto()
        mid_aberto = limies[2]
        if mid_aberto:
            rap = await db.obter_rua_analise_previsao(int(mid_aberto))
            if rap:
                payload["analise_mercado_aberto_rua"] = rap
    if tipo in (None, "rodovia"):
        payload["estatisticas_analise_rodovia"] = await db.estatisticas_acertos_analise_rodovia()
    if tipo in (None, "bitcoin"):
        payload["estatisticas_analise_bitcoin"] = await db.estatisticas_acertos_analise_bitcoin()
    return payload


@router.get("/status")
async def hub_status():
    return {"chroma_disponivel": vs.chroma_disponivel(), "caminho": vs.CHROMA_DIR}


@router.post("/registro")
async def hub_salvar(body: HubRegistroBody):
    tipo = _normalizar_tipo_registro(body.tipo, body.mercado)
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail=f"tipo inválido. Use: {', '.join(sorted(_TIPOS_VALIDOS))}")
    texto = _build_texto_registro(body)
    if not texto:
        raise HTTPException(400, detail="Envie `texto` ou os campos estruturados do registro.")
    if not vs.chroma_disponivel():
        raise HTTPException(503, detail="chromadb não instalado no servidor.")
    try:

        def _add():
            return vs.add_registro(
                tipo,
                texto,
                resposta_curta=body.resposta_curta,
            )

        rid = await _run_sync(_add)
    except vs.ChromaUnavailableError as e:
        raise HTTPException(503, detail=str(e)) from e
    except Exception as e:
        logger.exception("hub_salvar")
        raise HTTPException(500, detail=str(e)) from e
    return {"ok": True, "id": rid}


@router.get("/registros/{tipo}")
async def hub_listar(tipo: str, limit: int = 25):
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido")
    if not vs.chroma_disponivel():
        raise HTTPException(503, detail="chromadb não instalado.")
    try:

        def _list():
            return vs.listar_recentes(tipo, limit=limit)

        rows = await _run_sync(_list)
    except Exception as e:
        logger.exception("hub_listar")
        raise HTTPException(500, detail=str(e)) from e
    out: dict[str, Any] = {"tipo": tipo, "itens": rows}
    if vs.chroma_cliente_indisponivel():
        out["aviso"] = (
            "ChromaDB não pôde ser iniciado; notas vetoriais indisponíveis. "
            "Confirme `pip install -U 'chromadb>=1.5,<2'` e a pasta data/chroma_db."
        )
    return out


@router.delete("/registro-item")
async def hub_apagar_registro_item(
    tipo: str = Query(..., description="rua | bitcoin | rodovia"),
    registro_id: str = Query(..., alias="id", description="UUID do registo Chroma"),
):
    """
    Apaga uma nota por query string (recomendado no browser: evita 404 em proxies
    que tratam mal UUID no path).
    """
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido")
    if not vs.chroma_disponivel():
        raise HTTPException(503, detail="chromadb não instalado.")
    rid = (registro_id or "").strip()
    if not rid:
        raise HTTPException(400, detail="id inválido")
    try:

        def _del():
            return vs.apagar_registro(rid, tipo)

        ok = await _run_sync(_del)
    except Exception as e:
        logger.exception("hub_apagar_registro_item")
        raise HTTPException(500, detail=str(e)) from e
    if vs.chroma_cliente_indisponivel():
        raise HTTPException(503, detail="ChromaDB indisponível.")
    if not ok:
        raise HTTPException(
            404,
            detail="Registo não encontrado ou não pertence a este evento.",
        )
    return {"ok": True, "id": rid}


@router.delete("/registros/{tipo}/todos")
async def hub_apagar_todos_tipo(tipo: str):
    """Apaga todas as notas ChromaDB do evento (irreversível)."""
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido")
    if not vs.chroma_disponivel():
        raise HTTPException(503, detail="chromadb não instalado.")
    try:

        def _del_all():
            return vs.apagar_registros_por_tipo(tipo)

        n = await _run_sync(_del_all)
    except Exception as e:
        logger.exception("hub_apagar_todos_tipo")
        raise HTTPException(500, detail=str(e)) from e
    if vs.chroma_cliente_indisponivel():
        raise HTTPException(503, detail="ChromaDB indisponível.")
    return {"ok": True, "removidos": n}


@router.delete("/reset-dados/{tipo}")
async def hub_resetar_todos_dados_tipo(tipo: str):
    """
    Remove dados do tipo no SQLite + notas Chroma do mesmo tipo, exceto:
    - o registo mais recente em `palpita_resultado_rodada` (e linhas com o mesmo `market_id`);
    - a nota Chroma com `ts` mais recente para esse tipo.
    Endpoint destrutivo (confirmação no front).
    """
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido")
    try:
        sqlite_res = await db.apagar_todos_dados_tipo_evento(tipo)
        if tipo == "rua":
            rua_ai_probability.limpar_cache_probabilidade_rua()
        if tipo == "rodovia":
            rodovia_ai_probability.limpar_cache_probabilidade_rodovia()
        if tipo == "bitcoin":
            bitcoin_ai_probability.limpar_cache_probabilidade_bitcoin()
        chroma_removidos = 0
        chroma_id_preservado: Optional[str] = None
        if vs.chroma_disponivel():
            chroma_removidos, chroma_id_preservado = await _run_sync(
                vs.apagar_registros_por_tipo_exceto_mais_recente, tipo
            )
    except Exception as e:
        logger.exception("hub_resetar_todos_dados_tipo")
        raise HTTPException(500, detail=str(e)) from e
    payload: dict[str, Any] = {
        "ok": True,
        "tipo": tipo,
        "sqlite": sqlite_res,
        "chroma_removidos": int(chroma_removidos),
    }
    if chroma_id_preservado:
        payload["chroma_id_preservado"] = chroma_id_preservado
    return payload


@router.delete("/rua/reset-dados")
async def hub_resetar_todos_dados_rua():
    # Compat legado
    return await hub_resetar_todos_dados_tipo("rua")


@router.delete("/registros/{tipo}/{registro_id}")
async def hub_apagar_registro(tipo: str, registro_id: str):
    """Apaga uma nota pelo id (UUID)."""
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido")
    if not vs.chroma_disponivel():
        raise HTTPException(503, detail="chromadb não instalado.")
    rid = (registro_id or "").strip()
    if not rid:
        raise HTTPException(400, detail="registro_id inválido")
    try:

        def _del():
            return vs.apagar_registro(rid, tipo)

        ok = await _run_sync(_del)
    except Exception as e:
        logger.exception("hub_apagar_registro")
        raise HTTPException(500, detail=str(e)) from e
    if vs.chroma_cliente_indisponivel():
        raise HTTPException(503, detail="ChromaDB indisponível.")
    if not ok:
        raise HTTPException(404, detail="Registo não encontrado ou não pertence a este evento.")
    return {"ok": True, "id": rid}


@router.get("/buscar/{tipo}")
async def hub_buscar(tipo: str, q: str, k: int = 8):
    if tipo not in _TIPOS_VALIDOS:
        raise HTTPException(400, detail="tipo inválido")
    if not q.strip():
        raise HTTPException(400, detail="parâmetro q vazio")
    if not vs.chroma_disponivel():
        raise HTTPException(503, detail="chromadb não instalado.")
    try:

        def _q():
            return vs.buscar_semantica(tipo, q.strip(), k=min(k, 20))

        hits = await _run_sync(_q)
    except Exception as e:
        logger.exception("hub_buscar")
        raise HTTPException(500, detail=str(e)) from e
    out: dict[str, Any] = {"tipo": tipo, "consulta": q, "resultados": hits}
    if vs.chroma_cliente_indisponivel():
        out["aviso"] = "ChromaDB não pôde ser iniciado; sem busca semântica."
    return out


@router.post("/configuracoes/verificar-consistencia")
async def hub_verificar_consistencia_dados():
    """
    IA local: análise breve da consistência dos dados históricos,
    segmentada por Rua / Rodovia / Bitcoin.
    """
    try:
        return await hub_consistency_ai.analisar_consistencia_resultados_historico()
    except Exception as e:
        logger.exception("hub_verificar_consistencia_dados")
        raise HTTPException(502, detail=str(e)) from e


# ═══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS DO GERADOR DE SINAIS
# ═══════════════════════════════════════════════════════════════════════════════

@router.get("/sinal/rua")
async def hub_sinal_rua(
    market_id: Optional[int] = Query(None, description="ID do mercado (opcional)"),
    mais_de: Optional[int] = Query(None, description="Limiar 'Mais de X'"),
    ate: Optional[int] = Query(None, description="Limiar 'Até X'"),
):
    """
    Gera sinal de entrada para mercado Rua.
    
    Retorna:
    - sinal: "MAIS DE XX" | "ATÉ XX" | "NEUTRO - NÃO OPERAR"
    - confianca: 0-100
    - regra_aplicada: nome da regra de proteção (se houver)
    - indicadores: detalhes de todos os indicadores técnicos
    """
    try:
        from signal_generator import gerar_sinal_rua
        
        sinal = await gerar_sinal_rua(
            market_id=market_id,
            mais_de_lim=mais_de,
            ate_lim=ate,
        )
        return sinal
    except ImportError:
        raise HTTPException(500, detail="Módulo signal_generator não disponível")
    except Exception as e:
        logger.exception("hub_sinal_rua")
        raise HTTPException(500, detail=str(e)) from e


@router.get("/sinal/backtest")
async def hub_sinal_backtest(
    limite: int = Query(200, ge=50, le=500, description="Número de eventos para backtest"),
    tipo: str = Query("rua", description="Tipo de evento (rua, rodovia, bitcoin)"),
):
    """
    Executa backtest das regras de proteção.
    
    Retorna métricas de performance:
    - taxa_acerto_geral
    - metricas_por_regra (acerto por cada regra de proteção)
    - metricas_por_confianca (acerto por faixa de confiança)
    """
    try:
        from signal_generator import backtest_sinais
        
        resultado = await backtest_sinais(limite=limite, tipo_evento=tipo)
        return resultado
    except ImportError:
        raise HTTPException(500, detail="Módulo signal_generator não disponível")
    except Exception as e:
        logger.exception("hub_sinal_backtest")
        raise HTTPException(500, detail=str(e)) from e


@router.get("/sinal/indicadores")
async def hub_sinal_indicadores(
    limite_historico: int = Query(50, ge=10, le=100, description="Eventos para análise"),
):
    """
    Retorna os indicadores técnicos atuais para Rua.
    
    Útil para debug e visualização dos indicadores.
    """
    try:
        from rua_technical_indicators import calcular_ajuste_indicadores_rua
        
        rows = await db.listar_palpita_resultados(tipo_evento="rua", limite=limite_historico)
        
        if len(rows) < 5:
            return {
                "ok": False,
                "erro": f"Histórico insuficiente ({len(rows)} eventos, mínimo 5)",
            }
        
        # Extrair limiar do último evento
        ultimo = rows[0]
        import re
        label = ultimo.get("opcao_mais_de_label") or ""
        m = re.search(r"(\d+)", str(label))
        limiar = int(m.group(1)) if m else 82
        
        resultado = calcular_ajuste_indicadores_rua(rows, limiar, limiar)
        
        return {
            "ok": True,
            "limiar": limiar,
            "eventos_analisados": len(rows),
            "resultado": resultado,
        }
    except ImportError:
        raise HTTPException(500, detail="Módulo rua_technical_indicators não disponível")
    except Exception as e:
        logger.exception("hub_sinal_indicadores")
        raise HTTPException(500, detail=str(e)) from e


