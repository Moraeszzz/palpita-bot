"""
Probabilidade subjetiva para a próxima rodada Rua («Mais de N» vs «Até N»).

Modelo local reduzido: histórico oficial ponderado no tempo, bónus de racha nas três
últimas rodadas, ajuste opcional por indicadores técnicos (`rua_technical_indicators`)
e mistura com a IA local quando disponível. O filtro por `fluxo_relativo` (FR)
em `fatores_temporais` permanece opcionalmente a `None` para compatibilidade com
payloads antigos e com o filtro FR configurável em `rua_lab_param`.

Saída «Mais de» / «Até»: RUA_INVERT=1 (alias INVERT_RUA) troca P(Mais)↔P(Até).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Optional

import aiohttp
import local_ai as lai

try:
    import config as _app_config

    _app_config.load_config()
except ImportError:
    try:
        from dotenv import load_dotenv

        _ROOT_RUA = os.path.dirname(os.path.abspath(__file__))
        load_dotenv(os.path.join(_ROOT_RUA, ".env"))
    except ImportError:
        pass

from rua_lab_param import (
    ajuste_prob_por_fatores_parametrizado,
    encolher_prob_mais_de_meio_termo_fr_w,
    parse_rua_lab_weights,
)
from rua_technical_indicators import calcular_ajuste_indicadores_rua, resumo_indicadores_para_ia

import database as db
from api_client import REQUEST_TIMEOUT
from hub_dropout import ajustar_peso_blend_modelo_local
from palpita_public import (
    get_market,
    get_orderbook_with_meta,
    list_open_markets_all_pages,
    pick_latest_market_id_per_tipo,
)
from palpita_resultados_watcher import _classificar_mais_ate

logger = logging.getLogger(__name__)

_rua_ia_cooldown_until: float = 0.0


def _client_timeout_ia_rua() -> aiohttp.ClientTimeout:
    try:
        total = float(os.environ.get("RUA_IA_HTTP_TIMEOUT_SEC", "120"))
    except (TypeError, ValueError):
        total = 120.0
    total = max(25.0, min(300.0, total))
    return aiohttp.ClientTimeout(total=total, connect=min(30.0, total * 0.25))


def _ia_rua_remota_desligada() -> bool:
    v = (os.environ.get("RUA_IA_DISABLE") or "").strip().lower()
    return v in {"1", "true", "yes", "on"}


def _rua_ia_cooldown_seg() -> float:
    try:
        return max(60.0, min(7200.0, float(os.environ.get("RUA_IA_COOLDOWN_AFTER_429_SEC", "600"))))
    except (TypeError, ValueError):
        return 600.0


def _registar_cooldown_ia_rua() -> None:
    global _rua_ia_cooldown_until
    _rua_ia_cooldown_until = time.time() + _rua_ia_cooldown_seg()


def _ia_rua_em_cooldown() -> bool:
    return time.time() < _rua_ia_cooldown_until


def _env_truthy_rua(*keys: str, default: str = "0") -> bool:
    raw = ""
    for k in keys:
        v = (os.environ.get(k) or "").strip()
        if v:
            raw = v
            break
    if not raw:
        raw = default
    return raw.lower() not in {"0", "false", "no", "off"}


RUA_INVERTER_SINAL = _env_truthy_rua("RUA_INVERT", "INVERT_RUA", default="0")


def _openrouter_key_presente() -> bool:
    return lai.local_ai_habilitada()


def _mensagem_resumo_sufixo_ia() -> str:
    if not _openrouter_key_presente():
        return (
            "Para um comentário gerado por IA com aprendizagem sobre erros (histórico CERTO/ERRADO no hub), "
            "ative a IA local no .env (LOCAL_AI_ENABLED=1) e reinicie o processo (ex.: python run_bot.py). "
            "Modelo recomendado: LOCAL_AI_MODEL=qwen2.5:7b-instruct"
        )
    return (
        "A IA local está ativa, mas a resposta não foi aplicada "
        "(servidor local indisponível, modelo ausente ou JSON inválido). Veja no terminal avisos «Local AI:». "
        "Com a IA ativa, o resumo passa a usar o desempenho das previsões anteriores."
    )


REGRAS_PREVISAO_RUA_PT = (
    "**ENTRADA** = sempre a perna com **maior probabilidade** (se essa probabilidade for ≥ 51%, é a única com maioria). "
    "**Acerto** = a ENTRADA coincide com o vencedor oficial da rodada; **Erro** = não coincide. "
    "O modelo local usa histórico oficial ponderado, racha nas três últimas rodadas, ajuste opcional por indicadores "
    "(RSI, médias, streak, etc., sobre a série de contagens) e filtro FR quando aplicável; a mistura com a IA usa essa referência. "
    "Cada mercado tem **uma única** análise gravada à abertura."
)


def _modelo_local_efetivo() -> str:
    return (os.environ.get("LOCAL_AI_MODEL") or lai.LOCAL_AI_MODEL).strip()


CACHE_TTL_SEC = float(os.environ.get("RUA_PROB_CACHE_TTL_SEC", "120"))

_cache_payload: Optional[dict[str, Any]] = None
_cache_market_id: Optional[int] = None
_cache_ts: float = 0.0


def _lado_vencedor_resultado(resultado_label: Optional[str]) -> Optional[str]:
    if not resultado_label:
        return None
    s = resultado_label.strip().lower()
    if re.search(r"mais\s+de", s) or (s.startswith("mais") and "de" in s):
        return "mais_de"
    if re.search(r"at[eé]", s):
        return "ate"
    return None


def _inteiro_primeiro_numero(texto: Optional[str]) -> Optional[int]:
    if not texto:
        return None
    m = re.search(r"(\d{1,4})", str(texto))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _valor_numerico_rodada(r: dict[str, Any]) -> Optional[float]:
    cf = r.get("contagem_final")
    if cf is not None and cf != "":
        try:
            return float(cf)
        except (TypeError, ValueError):
            pass
    lab = (r.get("resultado_label") or "").strip()
    if lab:
        m = re.search(r"mais\s+de\s+(\d{1,4})", lab, re.I)
        if m:
            return float(int(m.group(1)) + 1)
        m = re.search(r"at[eé]\s+(\d{1,4})", lab, re.I)
        if m:
            return float(int(m.group(1)))
    side = _lado_vencedor_resultado(lab or None)
    n_mais = _inteiro_primeiro_numero(r.get("opcao_mais_de_label"))
    n_ate = _inteiro_primeiro_numero(r.get("opcao_ate_label"))
    if side == "mais_de" and n_mais is not None:
        return float(n_mais + 1)
    if side == "ate" and n_ate is not None:
        return float(n_ate)
    return None


def _encolher_prob_mais_de_meio_termo_fr(
    prob_mais_de: float, fatores: dict[str, Any]
) -> tuple[float, float]:
    return encolher_prob_mais_de_meio_termo_fr_w(prob_mais_de, fatores, parse_rua_lab_weights())


def _fatores_minimos_rua() -> dict[str, Any]:
    """Sem cálculo de FR: o encolher por meio-termo não altera a probabilidade."""
    return {"fluxo_relativo": None}


def _fluxo_relativo_market_orderbook(
    market: Optional[dict[str, Any]],
    orderbook: Optional[dict[str, Any]],
    mais_sid: Optional[int],
    ate_sid: Optional[int],
) -> Optional[float]:
    """
    Estima FR = pressão do «Mais de» / pressão do «Até».
    Prioriza impliedProb da seleção no mercado; fallback para quantidade no book.
    """
    m = market if isinstance(market, dict) else {}
    sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
    by_id: dict[int, dict[str, Any]] = {}
    for s in sels:
        sid = s.get("id")
        if sid is None:
            sid = s.get("selectionId")
        try:
            by_id[int(sid)] = s
        except (TypeError, ValueError):
            continue

    if mais_sid is not None and ate_sid is not None:
        try:
            s_mais = by_id.get(int(mais_sid)) or {}
            s_ate = by_id.get(int(ate_sid)) or {}
            p_mais = float(s_mais.get("impliedProb")) if s_mais.get("impliedProb") is not None else None
            p_ate = float(s_ate.get("impliedProb")) if s_ate.get("impliedProb") is not None else None
            if p_mais is not None and p_ate is not None and p_mais > 0 and p_ate > 0:
                fr = p_mais / p_ate
                return max(0.05, min(20.0, float(fr)))
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    ob = orderbook if isinstance(orderbook, dict) else {}
    ob_sels = [s for s in (ob.get("selections") or []) if isinstance(s, dict)]
    ob_by_id: dict[int, dict[str, Any]] = {}
    for s in ob_sels:
        sid = s.get("selectionId")
        try:
            ob_by_id[int(sid)] = s
        except (TypeError, ValueError):
            continue

    def _book_pressure(sel: Optional[dict[str, Any]]) -> float:
        if not isinstance(sel, dict):
            return 0.0
        bids = [x for x in (sel.get("bids") or []) if isinstance(x, dict)]
        asks = [x for x in (sel.get("asks") or []) if isinstance(x, dict)]
        acc = 0.0
        for row in bids[:5]:
            try:
                acc += max(0.0, float(row.get("quantity") or row.get("amount") or 0.0))
            except (TypeError, ValueError):
                continue
        for row in asks[:5]:
            try:
                acc += 0.35 * max(0.0, float(row.get("quantity") or row.get("amount") or 0.0))
            except (TypeError, ValueError):
                continue
        return acc

    try:
        if mais_sid is None or ate_sid is None:
            return None
        p_mais = _book_pressure(ob_by_id.get(int(mais_sid)))
        p_ate = _book_pressure(ob_by_id.get(int(ate_sid)))
        if p_mais <= 0 or p_ate <= 0:
            return None
        fr = p_mais / p_ate
        return max(0.05, min(20.0, float(fr)))
    except (TypeError, ValueError, ZeroDivisionError):
        return None


async def _calcular_fluxo_relativo_rua(
    market_id: Optional[int],
    opcao_mais_de_id: Optional[int],
    opcao_ate_id: Optional[int],
) -> Optional[float]:
    if market_id is None or opcao_mais_de_id is None or opcao_ate_id is None:
        return None
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            m = await get_market(session, int(market_id))
            _meta, ob = await get_orderbook_with_meta(session, int(market_id), limit=15)
        return _fluxo_relativo_market_orderbook(
            m,
            ob,
            int(opcao_mais_de_id),
            int(opcao_ate_id),
        )
    except Exception:
        logger.debug("falha ao calcular fluxo_relativo para mercado Rua %s", market_id, exc_info=True)
        return None


def _bonus_racha_tres_ultimas(rows: list[dict[str, Any]]) -> float:
    sides: list[str] = []
    for r in rows[:3]:
        s = _lado_vencedor_resultado(r.get("resultado_label"))
        if s in ("mais_de", "ate"):
            sides.append(s)
    if len(sides) < 3:
        return 0.0
    if all(x == "mais_de" for x in sides):
        return 0.06
    if all(x == "ate" for x in sides):
        return -0.06
    return 0.0


def _probabilidade_ponderada_temporal(
    rows: list[dict[str, Any]], alpha: float = 1.0
) -> tuple[float, int, int, float]:
    wm = wa = 0.0
    tw = 0.0
    wins_m = wins_a = 0
    for i, r in enumerate(rows):
        side = _lado_vencedor_resultado(r.get("resultado_label"))
        if side not in ("mais_de", "ate"):
            continue
        w = 1.0 / (1.0 + i * 0.14)
        tw += w
        if side == "mais_de":
            wm += w
            wins_m += 1
        else:
            wa += w
            wins_a += 1
    if tw <= 0:
        return 0.5, 0, 0, 0.0
    pm = (wm + alpha) / (tw + 2.0 * alpha)
    return pm, wins_m, wins_a, tw


def _resumo_pt_fallback_inteligente(
    mais_de_lim: int,
    ate_lim: int,
    wins_m: int,
    wins_a: int,
) -> str:
    return (
        f"Análise local (sem API de IA remota): frequência temporal ponderada "
        f"(«Mais de» {wins_m}× vs «Até» {wins_a}× nas rodadas classificadas) e racha nas 3 últimas. "
        f"Alvo desta rodada: «Mais de {mais_de_lim}» / «Até {ate_lim}». "
        f"{_mensagem_resumo_sufixo_ia()}"
    )


def _fallback_estatistico(
    rows: list[dict[str, Any]],
    mais_de_lim: int,
    ate_lim: int,
    fatores: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    pm, wins_m, wins_a, _tw = _probabilidade_ponderada_temporal(rows, alpha=1.0)
    total = wins_m + wins_a
    pm += _bonus_racha_tres_ultimas(rows)
    pm = max(0.0, min(1.0, pm))
    pm_laplace_pre_ensemble = round(pm, 4)
    ft = fatores if fatores is not None else _fatores_minimos_rua()
    ind_meta = calcular_ajuste_indicadores_rua(rows, mais_de_lim, ate_lim)
    delta_ind = float(ind_meta.get("delta_pm") or 0.0)
    ft["indicadores_tecnicos"] = ind_meta
    ft["delta_pm_indicadores"] = round(delta_ind, 5)
    pm = pm + delta_ind
    pm = max(0.0, min(1.0, pm))
    pm = ajuste_prob_por_fatores_parametrizado(pm, ft, parse_rua_lab_weights())
    ensemble_rua = ft.pop("_ensemble_rua_meta", None)
    pm = max(0.0, min(1.0, pm))
    pa = max(0.0, min(1.0, 1.0 - pm))
    resumo = _resumo_pt_fallback_inteligente(mais_de_lim, ate_lim, wins_m, wins_a)
    return {
        "probabilidade_mais_de": round(pm, 4),
        "probabilidade_ate": round(pa, 4),
        "fonte": "heuristica_local",
        "modelo": None,
        "resumo_pt": resumo,
        "confianca": "baixa" if total < 8 else ("media" if total < 25 else "alta"),
        "n_amostras_classificadas": total,
        "n_linhas_historico": len(rows),
        "ensemble_rua": ensemble_rua,
        "pm_laplace_pre_ensemble": pm_laplace_pre_ensemble,
    }


def _historico_compacto(rows: list[dict[str, Any]], max_linhas: int = 40) -> str:
    linhas: list[str] = []
    for r in rows[:max_linhas]:
        mid = r.get("market_id")
        res = (r.get("resultado_label") or "—").replace("\n", " ")
        cf = r.get("contagem_final")
        mais = (r.get("opcao_mais_de_label") or "")[:40]
        ate = (r.get("opcao_ate_label") or "")[:40]
        cf_s = str(cf) if cf is not None else "—"
        linhas.append(f"id={mid} | vencedor={res} | contagem={cf_s} | opções: {mais} / {ate}")
    return "\n".join(linhas) if linhas else "(sem linhas)"


async def _carregar_blocos_contexto_ia(rows: list[dict[str, Any]]) -> tuple[str, str]:
    del rows
    try:
        det = await db.listar_ultimos_acertos_analise_rua_detalhe(15)
    except Exception:
        logger.exception("listar_ultimos_acertos_analise_rua_detalhe")
        det = []
    if not det:
        perf = (
            "Desempenho das nossas previsões anteriores (ENTRADA do modelo vs resultado oficial): "
            "ainda sem histórico CERTO/ERRADO suficiente — calibra a confiança como média/baixa."
        )
    else:
        lines = []
        for r in det:
            lado = r.get("esperado_lado") or "?"
            ac = r.get("acerto_analise") or "?"
            pm = float(r.get("prob_mais_de") or 0.0)
            pa = float(r.get("prob_ate") or 0.0)
            mid = r.get("market_id")
            lines.append(
                f"  mercado {mid}: entrada_prevista={lado} | P_mais_de={pm:.3f} P_ate={pa:.3f} → {ac}"
            )
        perf = (
            "Desempenho recente das nossas previsões (mais recente primeiro). "
            "Se houver sequência de ERRADO, não confies em padrões frágeis; se CERTO, reforça coerência com a referência numérica.\n"
            + "\n".join(lines)
        )
    return "", perf


def _extrair_json_obj(texto: str) -> Optional[dict[str, Any]]:
    texto = texto.strip()
    if not texto:
        return None
    if "```" in texto:
        partes = texto.split("```")
        for p in partes:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{"):
                texto = p
                break
    i = texto.find("{")
    j = texto.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return None
    try:
        return json.loads(texto[i : j + 1])
    except json.JSONDecodeError:
        return None


def _parse_json_resposta_ia(content: str, provedor: str) -> Optional[dict[str, Any]]:
    parsed = _extrair_json_obj(content)
    if parsed is not None:
        return parsed
    preview = (content or "").strip().replace("\r", " ").replace("\n", " ")
    if len(preview) > 480:
        preview = preview[:480] + "…"
    if preview:
        logger.warning(
            "%s: corpo da resposta sem JSON válido (confira LOCAL_AI_MODEL e o prompt). Trecho: %s",
            provedor,
            preview,
        )
    else:
        logger.warning("%s: resposta vazia (sem texto no message.content).", provedor)
    return None


def _fatores_txt(fatores: dict[str, Any]) -> str:
    ind = (fatores or {}).get("indicadores_tecnicos") if isinstance(fatores, dict) else None
    if isinstance(ind, dict) and ind.get("ativo") and not ind.get("indicadores", {}).get(
        "nota"
    ) == "amostras_insuficientes":
        return (
            "Indicadores técnicos (série de contagens finais e durações) foram calculados sobre o histórico; "
            "o ajuste ΔP(Mais) já entra na referência numérica abaixo. Usa-os como contexto, sem contradizer "
            "gravemente a referência salvo divergência bem fundamentada no texto das rodadas."
        )
    return (
        "O modelo local baseia-se em histórico ponderado temporal, racha nas três últimas rodadas "
        "e (quando há dados) indicadores técnicos leves; a referência numérica abaixo é a base para alinhar a tua resposta."
    )


def _bloco_referencia_aprendizagem(base_fb: dict[str, Any], mais_de_lim: int, ate_lim: int) -> str:
    pm_b = float(base_fb.get("probabilidade_mais_de", 0.5))
    pa_b = float(base_fb.get("probabilidade_ate", 0.5))
    n = int(base_fb.get("n_amostras_classificadas") or 0)
    conf = str(base_fb.get("confianca") or "media")
    return f"""REFERÊNCIA DO MODELO DE APRENDIZAGEM (histórico oficial ponderado + racha; base para alinhar com acertos reais):
- P(«Mais de {mais_de_lim}») ≈ {pm_b:.3f}
- P(«Até {ate_lim}») ≈ {pa_b:.3f}
- Rodadas com vencedor classificável: {n} (confiança heurística local: {conf})

As tuas probabilidades no JSON devem **alinhar-se** a esta referência. Só diverge moderadamente (~0,08–0,12 numa perna) se o histórico textual ou o desempenho passado das previsões do hub o justificarem — e explica no resumo. Objectivo: melhorar a taxa de acerto da ENTRADA nesta rodada, não gerar percentagens extremas."""


def _mensagens_probabilidade_ia(
    historico_txt: str,
    mais_de_lim: int,
    ate_lim: int,
    fatores: dict[str, Any],
    base_fb: dict[str, Any],
    metricas_serie_txt: str = "",
    desempenho_previsoes_txt: str = "",
) -> tuple[str, str]:
    del fatores
    extra_txt = (metricas_serie_txt or "").strip()
    system = (
        "Você é um analista de mercados de previsão (Palpita / Rua). "
        "Integra: (1) histórico de rodadas com resultados; "
        "(2) referência numérica de aprendizagem abaixo; "
        "(3) desempenho passado das NOSSAS previsões (CERTO vs ERRADO). "
        "O campo resumo_pt deve ser uma síntese em português, não genérica. "
        "Respondes APENAS um objeto JSON, sem markdown, sem texto fora do JSON."
    )
    ft = _fatores_txt({})
    ref = _bloco_referencia_aprendizagem(base_fb, mais_de_lim, ate_lim)
    dp = desempenho_previsoes_txt.strip() or "(sem histórico de desempenho das previsões)"
    user = f"""Dados recentes (rodadas Rua já fechadas — «Mais de N» ganha se contagem >= N+1, «Até N» se contagem <= N):

{historico_txt}

{extra_txt}

{ft}

{ref}

{dp}

IMPORTANTE — Mercado **em curso** na Palpita (rodada **atual**, aberta agora): pernas «Mais de {mais_de_lim}» e «Até {ate_lim}».
As probabilidades pedidas são para **esta rodada atual** (resultado ao fecho deste mercado aberto), não para rodadas antigas.

Tarefa: estima probabilidades (0 a 1) de «Mais de {mais_de_lim}» ou «Até {ate_lim}» ser a perna **vencedora nesta rodada**, usando o pacote de dados acima para maximizar a probabilidade de **acerto** da ENTRADA (maior probabilidade) face ao resultado oficial.

O campo **resumo_pt** (obrigatório, 4–6 frases em português claro para leigos) deve:
- Mencionar explicitamente «Mais de {mais_de_lim}», «Até {ate_lim}» e «nesta rodada» ou «rodada atual».
- Explicar o alinhamento (ou ajuste moderado) face à referência numérica de aprendizagem.
- Integrar o bloco de **desempenho das previsões anteriores** quando não for \"(sem histórico...)\": se houve ERRADO, explica cautela; se CERTO, reforça coerência.

Passo final — **depois** de sintetizares tudo acima (incluindo o que vais escrever em resumo_pt), define o campo **entrada_lado**:
- "mais_de" se a tua conclusão integrada favorece «Mais de {mais_de_lim}» nesta rodada;
- "ate" se favorece «Até {ate_lim}»;
- "empate" só se considerares genuinamente equilibrado (evita empate por omissão).

**entrada_lado** deve ser coerente com resumo_pt (mesma recomendação; sem contradições).

Devolve estritamente este JSON:
{{"probabilidade_mais_de":0.0,"probabilidade_ate":0.0,"resumo_pt":"3-5 frases em português","confianca":"baixa|media|alta","entrada_lado":"mais_de"|"ate"|"empate"}}

probabilidade_mais_de + probabilidade_ate deve ser aproximadamente 1."""
    return system, user


def _peso_blend_aprendizagem(n_amostras: int) -> float:
    n = max(0, int(n_amostras))
    base = max(0.2, min(0.75, float(os.environ.get("RUA_BLEND_PESO_HISTORICO_BASE", "0.40"))))
    step = max(0.0, min(0.02, float(os.environ.get("RUA_BLEND_PESO_HISTORICO_POR_AMOSTRA", "0.006"))))
    mx = max(0.35, min(0.92, float(os.environ.get("RUA_BLEND_PESO_HISTORICO_MAX", "0.55"))))
    return min(mx, base + min(n, 30) * step)


def _normalizar_entrada_lado(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower().replace("-", "_")
    if s in ("mais_de", "maisde", "mais"):
        return "mais_de"
    if s in ("ate", "até", "ate_"):
        return "ate"
    if s in ("empate", "tie", "emp"):
        return "empate"
    return None


def _elevar_perna(pm: float, pa: float, lado: str) -> tuple[float, float]:
    diff = abs(pm - pa)
    bump = max(0.02, diff / 2.0 + 0.01) if diff > 1e-9 else 0.03
    if lado == "mais_de":
        pm = min(0.99, pm + bump)
        pa = 1.0 - pm
    else:
        pa = min(0.99, pa + bump)
        pm = 1.0 - pa
    s = pm + pa
    if s > 0:
        pm, pa = pm / s, pa / s
    return pm, pa


def _aplicar_entrada_integrada(
    payload: dict[str, Any],
    mais_de_lim: int,
    ate_lim: int,
) -> None:
    lado = _normalizar_entrada_lado(payload.get("entrada_lado_ia"))
    try:
        pm = float(payload.get("probabilidade_mais_de") or 0.0)
        pa = float(payload.get("probabilidade_ate") or 0.0)
    except (TypeError, ValueError):
        payload["entrada"] = {
            "lado": None,
            "rotulo": "—",
            "probabilidade": None,
            "percentual": None,
            "maioria_51": False,
        }
        return

    if lado is None:
        _definir_perna_prevista(payload)
        _definir_entrada_hub(payload, mais_de_lim, ate_lim)
        return

    if lado == "empate":
        _definir_perna_prevista(payload)
        _definir_entrada_hub(payload, mais_de_lim, ate_lim)
        return

    if lado == "mais_de" and pa >= pm:
        pm, pa = _elevar_perna(pm, pa, lado)
        payload["probabilidade_mais_de"] = round(pm, 4)
        payload["probabilidade_ate"] = round(pa, 4)
    elif lado == "ate" and pm >= pa:
        pm, pa = _elevar_perna(pm, pa, lado)
        payload["probabilidade_mais_de"] = round(pm, 4)
        payload["probabilidade_ate"] = round(pa, 4)

    payload["perna_prevista"] = lado
    _definir_entrada_hub(payload, mais_de_lim, ate_lim)

    ma = payload.get("modelo_aprendizagem")
    if isinstance(ma, dict):
        ma = dict(ma)
        ma["entrada"] = (
            "A ENTRADA segue o campo `entrada_lado` da IA (decisão integrada após histórico e resumo). "
            "Se a mistura com o modelo local invertia a perna face a essa decisão, as probabilidades finais foram alinhadas."
        )
        payload["modelo_aprendizagem"] = ma


def _definir_perna_prevista(payload: dict[str, Any]) -> None:
    try:
        pm = float(payload.get("probabilidade_mais_de") or 0.0)
        pa = float(payload.get("probabilidade_ate") or 0.0)
    except (TypeError, ValueError):
        payload["perna_prevista"] = "empate"
        return
    if pm > pa:
        payload["perna_prevista"] = "mais_de"
    elif pa > pm:
        payload["perna_prevista"] = "ate"
    else:
        payload["perna_prevista"] = "empate"


def _aplicar_inversao_output_rua(
    payload: dict[str, Any],
    mais_de_lim: int,
    ate_lim: int,
) -> None:
    if not RUA_INVERTER_SINAL:
        return
    try:
        pm = float(payload.get("probabilidade_mais_de") or 0.0)
        pa = float(payload.get("probabilidade_ate") or 0.0)
    except (TypeError, ValueError):
        return
    payload["probabilidade_mais_de"] = round(pa, 4)
    payload["probabilidade_ate"] = round(pm, 4)
    fb = payload.get("fallback_estatistico")
    if isinstance(fb, dict) and fb:
        try:
            pmb = float(fb.get("probabilidade_mais_de") or 0.0)
            pab = float(fb.get("probabilidade_ate") or 0.0)
            fb["probabilidade_mais_de"] = round(pab, 4)
            fb["probabilidade_ate"] = round(pmb, 4)
        except (TypeError, ValueError):
            pass
    el = _normalizar_entrada_lado(payload.get("entrada_lado_ia"))
    if el == "mais_de":
        payload["entrada_lado_ia"] = "ate"
    elif el == "ate":
        payload["entrada_lado_ia"] = "mais_de"
    _definir_perna_prevista(payload)
    _definir_entrada_hub(payload, mais_de_lim, ate_lim)
    ft = payload.get("fatores_temporais")
    if isinstance(ft, dict):
        ft["inversao_rua_ativa"] = True


def _definir_entrada_hub(
    payload: dict[str, Any],
    mais_de_lim: int,
    ate_lim: int,
) -> None:
    try:
        pm = float(payload.get("probabilidade_mais_de") or 0.0)
        pa = float(payload.get("probabilidade_ate") or 0.0)
    except (TypeError, ValueError):
        payload["entrada"] = {
            "lado": None,
            "rotulo": "—",
            "probabilidade": None,
            "percentual": None,
            "maioria_51": False,
        }
        return
    pv = payload.get("perna_prevista")
    if pv == "mais_de":
        payload["entrada"] = {
            "lado": "mais_de",
            "rotulo": f"Mais de {mais_de_lim}",
            "probabilidade": round(pm, 4),
            "percentual": round(pm * 100, 1),
            "maioria_51": pm >= 0.51,
        }
    elif pv == "ate":
        payload["entrada"] = {
            "lado": "ate",
            "rotulo": f"Até {ate_lim}",
            "probabilidade": round(pa, 4),
            "percentual": round(pa * 100, 1),
            "maioria_51": pa >= 0.51,
        }
    else:
        payload["entrada"] = {
            "lado": "empate",
            "rotulo": "Empate 50/50",
            "probabilidade": round(pm, 4),
            "percentual": round(pm * 100, 1),
            "maioria_51": False,
        }


def _payload_para_persistencia(payload: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "probabilidade_mais_de",
        "probabilidade_ate",
        "probabilidade_ia_bruta",
        "modelo_aprendizagem",
        "perna_prevista",
        "entrada",
        "resumo_pt",
        "confianca",
        "fonte",
        "modelo",
        "fatores_temporais",
        "fallback_estatistico",
        "pm_laplace_pre_ensemble",
        "n_linhas_historico",
        "n_amostras_classificadas",
        "proximo_mercado",
        "aviso",
        "regras_previsto_explicacao",
        "entrada_lado_ia",
        "ensemble_rua",
    )
    out: dict[str, Any] = {k: payload[k] for k in keys if k in payload}
    return out


def _consolidar_probabilidades_com_aprendizagem(
    ia: dict[str, Any],
    base_fb: dict[str, Any],
    *,
    peso_historico_override: Optional[float] = None,
    dropout_hub_meta: Optional[dict[str, Any]] = None,
) -> None:
    pm_b = float(base_fb["probabilidade_mais_de"])
    pa_b = float(base_fb["probabilidade_ate"])
    pm_i = float(ia.get("probabilidade_mais_de", 0.5))
    pa_i = float(ia.get("probabilidade_ate", 0.5))
    n = int(base_fb.get("n_amostras_classificadas") or 0)
    if peso_historico_override is not None:
        w = float(peso_historico_override)
    else:
        w = _peso_blend_aprendizagem(n)
    ia["probabilidade_ia_bruta"] = {
        "probabilidade_mais_de": round(pm_i, 4),
        "probabilidade_ate": round(pa_i, 4),
    }
    pm = w * pm_b + (1.0 - w) * pm_i
    pa = w * pa_b + (1.0 - w) * pa_i
    s = pm + pa
    if s > 0:
        pm, pa = pm / s, pa / s
    ia["probabilidade_mais_de"] = round(pm, 4)
    ia["probabilidade_ate"] = round(pa, 4)
    ma: dict[str, Any] = {
        "referencia_prob_mais_de": round(pm_b, 4),
        "referencia_prob_ate": round(pa_b, 4),
        "n_amostras_classificadas": n,
        "peso_historico_no_resultado": round(w, 4),
        "nota": (
            "As probabilidades finais combinam o modelo de aprendizagem (histórico temporal ponderado e racha) "
            "com a estimativa da IA; o peso do histórico aumenta com mais rodadas classificadas."
        ),
    }
    if dropout_hub_meta:
        ma["dropout_erro_hub"] = dropout_hub_meta
    ia["modelo_aprendizagem"] = ma


def _dict_saida_ia(
    parsed: dict[str, Any],
    fatores: dict[str, Any],
    *,
    fonte: str,
    modelo: str,
) -> dict[str, Any]:
    pm = float(parsed.get("probabilidade_mais_de", 0.5))
    pa = float(parsed.get("probabilidade_ate", 0.5))
    s = pm + pa
    if s > 0:
        pm, pa = pm / s, pa / s
    pm = max(0.0, min(1.0, pm))
    pa = max(0.0, min(1.0, pa))
    el = _normalizar_entrada_lado(parsed.get("entrada_lado"))
    out: dict[str, Any] = {
        "probabilidade_mais_de": round(pm, 4),
        "probabilidade_ate": round(pa, 4),
        "fonte": fonte,
        "modelo": modelo,
        "resumo_pt": str(parsed.get("resumo_pt") or "")[:1200],
        "confianca": str(parsed.get("confianca") or "media")[:20],
        "n_amostras_classificadas": None,
        "n_linhas_historico": None,
        "fatores_temporais": fatores,
        "entrada_lado_ia": el,
    }
    return out


async def _openrouter_probabilidade(
    historico_txt: str,
    mais_de_lim: int,
    ate_lim: int,
    fatores: dict[str, Any],
    base_fb: dict[str, Any],
    metricas_serie_txt: str = "",
    desempenho_previsoes_txt: str = "",
) -> Optional[dict[str, Any]]:
    if _ia_rua_remota_desligada():
        return None
    if _ia_rua_em_cooldown():
        logger.debug("IA local Rua: cooldown ativo; não chamando modelo nesta rodada.")
        return None
    if not lai.local_ai_habilitada():
        return None
    system, user = _mensagens_probabilidade_ia(
        historico_txt,
        mais_de_lim,
        ate_lim,
        fatores,
        base_fb,
        metricas_serie_txt,
        desempenho_previsoes_txt,
    )
    model = _modelo_local_efetivo()
    try:
        content = await lai.chat_text(
            system,
            user,
            temperature=0.18,
            max_tokens=1100,
        )
        if not content:
            logger.warning("Local AI: resposta vazia/indisponível no módulo Rua.")
            return None
        parsed = _parse_json_resposta_ia(content, "Local AI")
        if not parsed:
            return None
        return _dict_saida_ia(parsed, fatores, fonte="ia_local", modelo=model)
    except asyncio.TimeoutError:
        logger.warning(
            "Local AI: timeout (aumente LOCAL_AI_TIMEOUT_SEC/RUA_IA_HTTP_TIMEOUT_SEC); fallback heurística."
        )
        return None
    except aiohttp.ClientError as e:
        logger.warning("Local AI: erro de rede — %s", e)
        return None
    except Exception as e:
        logger.warning("Local AI: %s — %s", type(e).__name__, e)
        return None


async def obter_limies_mercado_rua_aberto() -> tuple[
    Optional[int],
    Optional[int],
    Optional[int],
    Optional[str],
    Optional[int],
    Optional[int],
]:
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            items = await list_open_markets_all_pages(session)
            ids = pick_latest_market_id_per_tipo(items)
            mid = ids.get("rua")
            if not mid:
                return None, None, None, None, None, None
            m = await get_market(session, int(mid))
            if not m:
                return None, None, None, None, None, None
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
            ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
            n_mais = _inteiro_primeiro_numero(ml)
            n_ate = _inteiro_primeiro_numero(al)
            slug = (m.get("slug") or "") or ""
            return n_mais, n_ate, int(mid), slug, mid_mais, mid_ate
    except Exception:
        logger.exception("obter_limies_mercado_rua_aberto")
        return None, None, None, None, None, None


def obter_cache_probabilidade_rua(market_id: int) -> Optional[dict[str, Any]]:
    global _cache_payload, _cache_market_id, _cache_ts
    if _cache_payload is None or _cache_market_id != market_id:
        return None
    if (time.time() - _cache_ts) >= CACHE_TTL_SEC:
        return None
    return dict(_cache_payload)


def definir_cache_probabilidade_rua(payload: dict[str, Any], market_id: int) -> None:
    global _cache_payload, _cache_market_id, _cache_ts
    _cache_payload = dict(payload)
    _cache_market_id = market_id
    _cache_ts = time.time()


def limpar_cache_probabilidade_rua() -> None:
    global _cache_payload, _cache_market_id, _cache_ts
    _cache_payload = None
    _cache_market_id = None
    _cache_ts = 0.0


async def disparar_analise_automatica_rua(market_id: int, limite_historico: int = 80) -> None:
    mid = int(market_id)
    if await db.obter_payload_analise_rua_json(mid):
        return
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            m = await get_market(session, mid)
            if not m:
                logger.warning("disparar_analise_automatica_rua: mercado %s não encontrado", market_id)
                return
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
        ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
        n_mais = _inteiro_primeiro_numero(ml)
        n_ate = _inteiro_primeiro_numero(al)
        if n_mais is None or n_ate is None:
            logger.warning(
                "disparar_analise_automatica_rua: limiares inválidos mid=%s ml=%s al=%s",
                market_id,
                ml,
                al,
            )
            return
        await analisar_probabilidade_rua(
            mais_de_lim=int(n_mais),
            ate_lim=int(n_ate),
            limite_historico=limite_historico,
            market_id_cache=int(market_id),
            opcao_mais_de_id=mid_mais,
            opcao_ate_id=mid_ate,
        )
    except Exception:
        logger.exception("disparar_analise_automatica_rua mid=%s", market_id)


async def analisar_probabilidade_rua(
    *,
    mais_de_lim: int,
    ate_lim: int,
    limite_historico: int = 80,
    market_id_cache: Optional[int] = None,
    opcao_mais_de_id: Optional[int] = None,
    opcao_ate_id: Optional[int] = None,
) -> dict[str, Any]:
    if market_id_cache is not None:
        frozen = await db.obter_payload_analise_rua_json(int(market_id_cache))
        if frozen is not None:
            out = dict(frozen)
            out["regras_previsto_explicacao"] = REGRAS_PREVISAO_RUA_PT
            pm_ctx = out.get("proximo_mercado") or {}
            md_i = pm_ctx.get("mais_de")
            at_i = pm_ctx.get("ate")
            if md_i is not None and at_i is not None:
                if not out.get("entrada"):
                    _definir_perna_prevista(out)
                    _definir_entrada_hub(out, int(md_i), int(at_i))
            return out

    lim = max(10, min(int(limite_historico), 400))
    rows = await db.listar_palpita_resultados(tipo_evento="rua", limite=lim)
    hist_txt = _historico_compacto(rows)
    fatores = _fatores_minimos_rua()
    fr_live = await _calcular_fluxo_relativo_rua(
        market_id_cache,
        opcao_mais_de_id,
        opcao_ate_id,
    )
    if fr_live is not None:
        fatores["fluxo_relativo"] = round(float(fr_live), 4)
    base_fb = _fallback_estatistico(rows, mais_de_lim, ate_lim, fatores=fatores)
    base_fb["fatores_temporais"] = fatores
    m_ctx = resumo_indicadores_para_ia(fatores.get("indicadores_tecnicos") or {})
    _, perf_ctx = await _carregar_blocos_contexto_ia(rows)

    async def _persistir_previsao(payload: dict[str, Any]) -> None:
        if market_id_cache is None:
            return
        if opcao_mais_de_id is None or opcao_ate_id is None:
            return
        to_save = _payload_para_persistencia(payload)
        to_save["regras_previsto_explicacao"] = REGRAS_PREVISAO_RUA_PT
        await db.tentar_persistir_analise_rua_inicial(
            int(market_id_cache),
            to_save,
            int(opcao_mais_de_id),
            int(opcao_ate_id),
        )

    ia = await _openrouter_probabilidade(
        hist_txt, mais_de_lim, ate_lim, fatores, base_fb, m_ctx, perf_ctx
    )
    if ia:
        ultimos_hub = await db.listar_ultimos_acertos_analise_rua_detalhe(50)
        w_raw = _peso_blend_aprendizagem(int(base_fb.get("n_amostras_classificadas") or 0))
        w_adj, drop_hub = ajustar_peso_blend_modelo_local(w_raw, ultimos_hub)
        _consolidar_probabilidades_com_aprendizagem(
            ia,
            base_fb,
            peso_historico_override=w_adj,
            dropout_hub_meta=drop_hub,
        )
        pm_fr, pa_fr = _encolher_prob_mais_de_meio_termo_fr(
            float(ia.get("probabilidade_mais_de", 0.5)), fatores
        )
        ia["probabilidade_mais_de"] = round(pm_fr, 4)
        ia["probabilidade_ate"] = round(pa_fr, 4)
        _aplicar_entrada_integrada(ia, mais_de_lim, ate_lim)
        ia["regras_previsto_explicacao"] = REGRAS_PREVISAO_RUA_PT
        ia["n_linhas_historico"] = len(rows)
        ia["n_amostras_classificadas"] = base_fb.get("n_amostras_classificadas")
        ia["ensemble_rua"] = base_fb.get("ensemble_rua")
        ia["pm_laplace_pre_ensemble"] = base_fb.get("pm_laplace_pre_ensemble")
        ia["fallback_estatistico"] = {
            "probabilidade_mais_de": base_fb["probabilidade_mais_de"],
            "probabilidade_ate": base_fb["probabilidade_ate"],
            "ensemble_rua": base_fb.get("ensemble_rua"),
            "pm_laplace_pre_ensemble": base_fb.get("pm_laplace_pre_ensemble"),
        }
        ia["proximo_mercado"] = {
            "mais_de": mais_de_lim,
            "ate": ate_lim,
        }
        ia["fatores_temporais"] = fatores
        _aplicar_inversao_output_rua(ia, mais_de_lim, ate_lim)
        if market_id_cache is not None:
            definir_cache_probabilidade_rua(ia, market_id_cache)
        await _persistir_previsao(ia)
        return ia

    out = dict(base_fb)
    out["proximo_mercado"] = {"mais_de": mais_de_lim, "ate": ate_lim}
    out["fallback_estatistico"] = None
    if not _openrouter_key_presente():
        out["aviso"] = (
            "IA local desligada — a análise usa só o modelo local estatístico (histórico ponderado e racha). "
            "Defina LOCAL_AI_ENABLED=1 e LOCAL_AI_MODEL no .env e reinicie."
        )
    else:
        out["aviso"] = (
            "Nenhuma resposta válida da IA nesta rodada (IA local falhou ou devolveu JSON inválido). "
            "Análise local em uso. Confira logs, LOCAL_AI_MODEL e servidor local (ex.: Ollama)."
        )
    _definir_perna_prevista(out)
    _definir_entrada_hub(out, mais_de_lim, ate_lim)
    _aplicar_inversao_output_rua(out, mais_de_lim, ate_lim)
    out["regras_previsto_explicacao"] = REGRAS_PREVISAO_RUA_PT
    if market_id_cache is not None:
        definir_cache_probabilidade_rua(out, market_id_cache)
    await _persistir_previsao(out)
    return out
