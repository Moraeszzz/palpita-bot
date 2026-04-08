"""
prediction_optimizer.py — Coleta dados históricos (análises + palpita), avalia desempenho,
opcionalmente persiste agregados (optimizer_dimensao_stats, learning_grupo_stats opt_analise|*),
atualiza pesos hub:* e hub_preferencia_estrategia, e integra backtest do simulation_lab.

`historico_predicoes_tipo` permanece reservado a operações de trading (operacao_id único);
métricas de análise vêm de *_analise_previsao + tabelas de otimização abaixo.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Optional

import aiosqlite

import database as db
from learning_engine import learning_grupo_key
from strategy_learning import extrair_chave_estrategia


def _parse_round_opens_at(s: Optional[str]) -> tuple[int, int, int]:
    """Retorna (dia_semana 0-6, hora, minuto) ou (0, 12, 0) se inválido."""
    if not s or not str(s).strip():
        return 0, 12, 0
    txt = str(s).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local = dt.astimezone()
        return local.weekday(), local.hour, local.minute
    except Exception:
        return 0, 12, 0


def _faixa_horario_label(hora: int) -> str:
    h = int(hora) % 24
    if 0 <= h < 6:
        return "madrugada"
    if 6 <= h < 12:
        return "manha"
    if 12 <= h < 18:
        return "tarde"
    return "noite"


def _local_grupo(tipo: str, row: dict[str, Any]) -> str:
    t = (tipo or "").strip().lower()
    if t == "rodovia":
        loc = row.get("rodovia_local") or row.get("palpita_rodovia_local")
        return str(loc).strip() if loc else "desconhecido"
    if t == "bitcoin":
        return "bitcoin"
    return "rua"


async def coletar_linhas_resolvidas(tipo_evento: str, limite: int = 800) -> list[dict[str, Any]]:
    """
    Cruza *_analise_previsao com palpita_resultado_rodada (dados reais).
    """
    tipo_evento = (tipo_evento or "").strip().lower()
    tab = {
        "rua": "rua_analise_previsao",
        "rodovia": "rodovia_analise_previsao",
        "bitcoin": "bitcoin_analise_previsao",
    }.get(tipo_evento)
    if not tab:
        return []
    lim = max(20, min(int(limite), 2000))
    sql = f"""
        SELECT r.*, p.round_opens_at, p.titulo_mercado, p.slug, p.rodovia_local AS palpita_rodovia_local
        FROM {tab} r
        INNER JOIN palpita_resultado_rodada p
          ON p.market_id = r.market_id AND p.tipo_evento = ?
        WHERE r.acerto_analise IN ('CERTO', 'ERRADO')
        ORDER BY r.rowid DESC
        LIMIT ?
    """
    async with aiosqlite.connect(db.DB_PATH) as conn:
        conn.row_factory = aiosqlite.Row
        cur = await conn.execute(sql, (tipo_evento, lim))
        rows = await cur.fetchall()
    return [dict(x) for x in rows]


def _contagem_dim(
    rows: list[dict[str, Any]],
    key_fn,
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"certos": 0, "erros": 0})
    for r in rows:
        k = key_fn(r)
        b = out[k]
        if r.get("acerto_analise") == "CERTO":
            b["certos"] += 1
        else:
            b["erros"] += 1
    return dict(out)


def agregar_metricas_por_mercado(
    dados: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Taxa global por mercado + dimensões: faixa_horario, estrategia, contexto."""
    resumo: dict[str, Any] = {}
    for tipo, rows in dados.items():
        certos = sum(1 for r in rows if r.get("acerto_analise") == "CERTO")
        erros = sum(1 for r in rows if r.get("acerto_analise") == "ERRADO")
        n = certos + erros
        resumo[tipo] = {
            "n": n,
            "certos": certos,
            "erros": erros,
            "taxa_acerto": round(certos / n, 4) if n else 0.0,
            "por_faixa_horario": {},
            "por_estrategia": {},
            "por_contexto": {},
        }
        if not rows:
            continue

        def key_faixa(r: dict[str, Any]) -> str:
            d, h, m = _parse_round_opens_at(r.get("round_opens_at"))
            return _faixa_horario_label(h)

        faixas = _contagem_dim(rows, key_faixa)
        for fk, v in faixas.items():
            tot = v["certos"] + v["erros"]
            resumo[tipo]["por_faixa_horario"][fk] = {
                "certos": v["certos"],
                "erros": v["erros"],
                "taxa": round(v["certos"] / tot, 4) if tot else 0.0,
            }

        def key_est(r: dict[str, Any]) -> str:
            return extrair_chave_estrategia(tipo, r.get("payload_json"))

        ests = _contagem_dim(rows, key_est)
        for ek, v in ests.items():
            tot = v["certos"] + v["erros"]
            resumo[tipo]["por_estrategia"][ek] = {
                "certos": v["certos"],
                "erros": v["erros"],
                "taxa": round(v["certos"] / tot, 4) if tot else 0.0,
            }

        if tipo == "rodovia":
            ctx = _contagem_dim(
                rows,
                lambda r: str((r.get("rodovia_local") or r.get("palpita_rodovia_local") or "desconhecido")).strip(),
            )
            for ck, v in ctx.items():
                tot = v["certos"] + v["erros"]
                resumo[tipo]["por_contexto"][ck] = {
                    "certos": v["certos"],
                    "erros": v["erros"],
                    "taxa": round(v["certos"] / tot, 4) if tot else 0.0,
                }
    return resumo


def _payload_dict(s: Any) -> Optional[dict[str, Any]]:
    if s is None:
        return None
    if isinstance(s, dict):
        return s
    if isinstance(s, str) and s.strip() and s.strip() != "{}":
        try:
            o = json.loads(s)
            return o if isinstance(o, dict) else None
        except Exception:
            return None
    return None


def indicadores_relevantes_por_mercado(
    dados: dict[str, list[dict[str, Any]]],
) -> dict[str, list[str]]:
    """
    Heurística simples: sub-chaves presentes em indicadores_tecnicos/indicadores em payloads CERTO.
    Não infere causalidade; serve como ranking descritivo.
    """
    out: dict[str, list[str]] = {}
    for tipo, rows in dados.items():
        freq: dict[str, int] = defaultdict(int)
        for r in rows:
            if r.get("acerto_analise") != "CERTO":
                continue
            p = _payload_dict(r.get("payload_json"))
            if not p:
                continue
            ft = p.get("fatores_temporais") if isinstance(p.get("fatores_temporais"), dict) else {}
            ind = ft.get("indicadores_tecnicos") if isinstance(ft.get("indicadores_tecnicos"), dict) else None
            if ind is None:
                ind = p.get("indicadores_tecnicos") if isinstance(p.get("indicadores_tecnicos"), dict) else {}
            inner = ind.get("indicadores") if isinstance(ind.get("indicadores"), dict) else ind
            if isinstance(inner, dict):
                for k in inner.keys():
                    freq[str(k)] += 1
        ranked = sorted(freq.keys(), key=lambda k: (-freq[k], k))[:12]
        out[tipo] = ranked
    return out


def _build_opt_analise_mappings(
    dados: dict[str, list[dict[str, Any]]],
) -> dict[str, tuple[int, int]]:
    """Agrega acertos/erros por learning_grupo_key com prefixo opt_analise|."""
    acc: dict[str, list[bool]] = defaultdict(list)
    for tipo, rows in dados.items():
        loc_default = _local_grupo(tipo, {})
        for r in rows:
            local = _local_grupo(tipo, r) if tipo != "rua" else loc_default
            d, h, mi = _parse_round_opens_at(r.get("round_opens_at"))
            base = learning_grupo_key(tipo, local, d, h, mi)
            gk = f"opt_analise|{base}"
            win = r.get("acerto_analise") == "CERTO"
            acc[gk].append(win)
    out: dict[str, tuple[int, int]] = {}
    for gk, wins in acc.items():
        ac = sum(1 for w in wins if w)
        er = sum(1 for w in wins if not w)
        out[gk] = (ac, er)
    return out


def _flatten_dimensoes_para_tabela(agregado: dict[str, Any]) -> list[dict[str, Any]]:
    linhas: list[dict[str, Any]] = []
    for mercado, bloco in agregado.items():
        if not isinstance(bloco, dict):
            continue
        for dim_name, sub in (
            ("faixa_horario", bloco.get("por_faixa_horario") or {}),
            ("estrategia", bloco.get("por_estrategia") or {}),
            ("contexto", bloco.get("por_contexto") or {}),
        ):
            if not isinstance(sub, dict):
                continue
            for dim_valor, vv in sub.items():
                if not isinstance(vv, dict):
                    continue
                linhas.append(
                    {
                        "mercado": mercado,
                        "dimensao": dim_name,
                        "dim_valor": str(dim_valor),
                        "acertos": int(vv.get("certos") or 0),
                        "erros": int(vv.get("erros") or 0),
                        "metadata_json": {"taxa": vv.get("taxa")},
                    }
                )
        n = int(bloco.get("n") or 0)
        if n > 0:
            certos = int(bloco.get("certos") if bloco.get("certos") is not None else round(float(bloco.get("taxa_acerto") or 0) * n))
            erros = int(bloco.get("erros") if bloco.get("erros") is not None else max(0, n - certos))
            linhas.append(
                {
                    "mercado": mercado,
                    "dimensao": "mercado_total",
                    "dim_valor": "all",
                    "acertos": certos,
                    "erros": erros,
                    "metadata_json": {"taxa": bloco.get("taxa_acerto")},
                }
            )
    return linhas


def _pesos_hub_desde_contagens(
    contagens: dict[str, dict[str, dict[str, int]]],
    *,
    min_amostras: int,
    min_taxa: float,
) -> dict[str, tuple[float, int, int]]:
    """
    hub:{tipo}:{chave} -> (peso, acertos, erros). Estratégias fracas recebem peso mínimo.
    """
    out: dict[str, tuple[float, int, int]] = {}
    for tipo, chaves in contagens.items():
        for chave, v in chaves.items():
            ac = int(v.get("certos") or 0)
            er = int(v.get("erros") or 0)
            n = ac + er
            if n < min_amostras:
                continue
            taxa = ac / n if n else 0.0
            nome = f"hub:{tipo}:{chave}"
            if taxa < min_taxa:
                peso = 0.12
            else:
                peso = 0.35 + 1.65 * math.pow(taxa, 1.15)
                peso = max(0.12, min(2.6, peso))
            out[nome] = (peso, ac, er)
    return out


def montar_resumo_json_saida(
    agregado: dict[str, Any],
    melhor_estrategia_por_tipo: dict[str, Any],
    indicadores: dict[str, list[str]],
    backtest: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Formato próximo ao exemplo do pedido (objeto por mercado)."""
    saida: dict[str, Any] = {}
    for mercado in ("rua", "rodovia", "bitcoin"):
        bl = agregado.get(mercado) or {}
        taxa = float(bl.get("taxa_acerto") or 0.0)
        melhor = melhor_estrategia_por_tipo.get(mercado)
        cfg: dict[str, Any] = {
            "indicadores": indicadores.get(mercado) or [],
            "estrategia_chave": (melhor or {}).get("chave"),
            "amostras_estrategia": (melhor or {}).get("n"),
        }
        if backtest and isinstance(backtest, dict):
            mb = backtest.get("melhores_por_tipo") or {}
            if mercado in mb and mb[mercado]:
                cfg["lab_trial"] = mb[mercado]
        saida[mercado] = {
            "taxa_acerto": round(taxa, 4),
            "n_amostras": int(bl.get("n") or 0),
            "melhor_config": cfg,
        }
    saida["_nota"] = (
        "Backtest multivariável usa simulation_lab (histórico resolvido). "
        "Métricas por dimensão em optimizer_dimensao_stats. "
        "Grupos opt_analise|* em learning_grupo_stats são só análises hub."
    )
    if backtest:
        saida["_backtest_execution_id"] = backtest.get("execution_id")
    return saida


async def executar_ciclo_otimizacao(
    *,
    limite_por_tipo: int = 500,
    min_amostras_estrategia: int = 5,
    min_taxa_descartar: float = 0.38,
    aplicar_hub_preferencia: bool = True,
    aplicar_pesos_hub: bool = True,
    persistir_dimensoes: bool = True,
    sincronizar_learning_opt: bool = True,
    rodar_backtest_lab: bool = True,
    lab_modo_rapido: bool = True,
) -> dict[str, Any]:
    """
    Pipeline: coleta → métricas → persistência opcional → hub_preferencia + pesos hub:* → lab opcional.
    """
    import strategy_learning as sl

    lim = max(50, min(int(limite_por_tipo), 2000))
    dados: dict[str, list[dict[str, Any]]] = {}
    for tipo in ("rua", "rodovia", "bitcoin"):
        dados[tipo] = await coletar_linhas_resolvidas(tipo, lim)

    agregado = agregar_metricas_por_mercado(dados)
    indicadores = indicadores_relevantes_por_mercado(dados)
    contagens = await db.calcular_contagens_estrategias_hub()

    melhor_por_tipo: dict[str, Any] = {}
    for tipo in ("rua", "rodovia", "bitcoin"):
        cont = contagens.get(tipo) or {}
        best_k, best_t, best_n = sl.melhor_estrategia(cont, min_amostras_estrategia)
        melhor_por_tipo[tipo] = {"chave": best_k, "taxa": best_t, "n": best_n}

    out: dict[str, Any] = {
        "ok": True,
        "amostras_por_mercado": {k: len(v) for k, v in dados.items()},
        "agregado": agregado,
        "melhor_estrategia": melhor_por_tipo,
        "indicadores_relevantes": indicadores,
    }

    if persistir_dimensoes:
        flat = _flatten_dimensoes_para_tabela(agregado)
        await db.substituir_optimizer_dimensao_stats(flat)

    if sincronizar_learning_opt:
        mappings = _build_opt_analise_mappings(dados)
        await db.substituir_learning_grupo_opt_analise(mappings)

    if aplicar_hub_preferencia:
        out["hub_preferencia"] = await db.aplicar_melhores_estrategias_hub(
            min_amostras=min_amostras_estrategia
        )

    if aplicar_pesos_hub:
        pesos_map = _pesos_hub_desde_contagens(
            contagens,
            min_amostras=max(3, min_amostras_estrategia),
            min_taxa=min_taxa_descartar,
        )
        await db.upsert_pesos_hub_por_chaves(pesos_map)
        out["pesos_hub_atualizados"] = len(pesos_map)

    backtest: Optional[dict[str, Any]] = None
    if rodar_backtest_lab:
        import simulation_lab as sim_lab

        backtest = await sim_lab.executar_laboratorio(
            limite_por_tipo=lim,
            com_relatorio_ia=False,
            mercado=None,
            start_date=None,
            end_date=None,
            modo_rapido=bool(lab_modo_rapido),
            min_entradas=15,
        )
        out["backtest_lab"] = {
            "execution_id": backtest.get("execution_id"),
            "baseline": backtest.get("baseline"),
            "melhores_por_tipo": backtest.get("melhores_por_tipo"),
            "otimizacao": backtest.get("otimizacao"),
        }

    out["resumo_saida"] = montar_resumo_json_saida(
        agregado,
        melhor_por_tipo,
        indicadores,
        backtest=out.get("backtest_lab"),
    )
    return out


async def resumo_leitura_rapida() -> dict[str, Any]:
    """Somente leitura: útil para GET sem alterar BD."""
    lim = int(os.environ.get("OPTIMIZER_LIMITE_PADRAO", "400"))
    dados = {
        "rua": await coletar_linhas_resolvidas("rua", lim),
        "rodovia": await coletar_linhas_resolvidas("rodovia", lim),
        "bitcoin": await coletar_linhas_resolvidas("bitcoin", lim),
    }
    agregado = agregar_metricas_por_mercado(dados)
    import strategy_learning as sl

    contagens = await db.calcular_contagens_estrategias_hub()
    melhor: dict[str, Any] = {}
    for tipo in ("rua", "rodovia", "bitcoin"):
        cont = contagens.get(tipo) or {}
        best_k, best_t, best_n = sl.melhor_estrategia(cont, 5)
        melhor[tipo] = {"chave": best_k, "taxa": best_t, "n": best_n}
    ind = indicadores_relevantes_por_mercado(dados)
    return montar_resumo_json_saida(agregado, melhor, ind, backtest=None)
