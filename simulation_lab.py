"""
Laboratório de simulação OFFLINE: varre combinações de variáveis definidas em `config.py`
(ENV_DEFAULTS / SIMULACAO_LAB_*) sobre histórico já resolvido — NÃO grava preferências nem altera produção.

Usa payloads gravados (probabilidades + fatores_temporais) para estimar cenários contrafactuais.
Gera relatório narrativo via IA local (opcional).
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

import database as db
from config import (
    SIMULACAO_LAB_BITCOIN_CHAVES_INDICADORES,
    SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS,
    SIMULACAO_LAB_RODOVIA_CHAVES_INDICADORES,
    SIMULACAO_LAB_RUA_CHAVES_INDICADORES,
    simulacao_lab_documentacao_parametros,
    simulacao_lab_valores_candidatos_chave,
)
from hub_consistency_ai import _chat_local
from rua_lab_param import recomputar_probabilidade_rua_lab

_LAB_CHAVES_PERMITIDAS: frozenset[str] = frozenset(
    {
        "RUA_INVERT",
        "BITCOIN_NEUTRAL_MARGIN",
        "BITCOIN_INVERTER_SINAL",
        "RODOVIA_INVERTER_PARAMETROS",
        "RODOVIA_MARGE_LIMIAR_EXTREMO",
    }
    | set(SIMULACAO_LAB_RUA_CHAVES_INDICADORES)
    | set(SIMULACAO_LAB_RODOVIA_CHAVES_INDICADORES)
    | set(SIMULACAO_LAB_BITCOIN_CHAVES_INDICADORES)
)


def _chave_permitida_lab(k: str) -> bool:
    kk = str(k or "").strip().upper()
    return kk in _LAB_CHAVES_PERMITIDAS


def _filtrar_relatorio_ia(texto: str) -> str:
    """
    Garante que o relatório proponha apenas chaves existentes no config.py.
    Linhas com KEY=valor fora da allowlist são removidas.
    """
    if not texto:
        return texto
    removidas = 0
    out: list[str] = []
    for ln in str(texto).splitlines():
        m = re.search(r"\b([A-Z][A-Z0-9_]{2,})\s*=", ln)
        if m:
            key = m.group(1).strip().upper()
            if not _chave_permitida_lab(key):
                removidas += 1
                continue
        out.append(ln)
    if removidas > 0:
        out.append("")
        out.append(
            f"[Filtro LAB] {removidas} sugestão(ões) com parâmetros fora do config.py foram removidas automaticamente."
        )
    return "\n".join(out).strip()


def _sugestoes_deterministicas(
    baseline: dict[str, Any],
    trials_out: list[dict[str, Any]],
) -> list[str]:
    """
    Gera sugestões acionáveis a partir dos próprios resultados da simulação.
    Sempre retorna pelo menos 1 linha (manter config atual quando não há ganho).
    """
    tips: list[str] = []
    for tipo in ("rua", "rodovia", "bitcoin"):
        base = baseline.get(tipo) if isinstance(baseline, dict) else None
        if not isinstance(base, dict):
            continue
        btx = float(base.get("taxa_pct") or 0.0)
        cand = [x for x in (trials_out or []) if str(x.get("alvo") or "") == tipo and int(x.get("decisoes") or 0) > 0]
        if not cand:
            continue
        cand.sort(key=lambda x: (-(float(x.get("taxa_pct") or 0.0)), -(int(x.get("decisoes") or 0))))
        best = cand[0]
        delta = float(best.get("delta_vs_baseline_pp") or 0.0)
        rot = str(best.get("rotulo") or "").strip()
        kv = re.findall(r"\b([A-Z][A-Z0-9_]{2,})\s*=\s*([^\s·,\)\]]+)", rot)
        kv = [(k, v) for (k, v) in kv if _chave_permitida_lab(k)]
        pref = {"rua": "Rua", "rodovia": "Rodovia", "bitcoin": "Bitcoin"}.get(tipo, tipo)
        if delta > 0.0 and kv:
            sug = ", ".join([f"{k}={v}" for (k, v) in kv])
            tips.append(
                f"- {pref}: testar {sug} (melhor simulação: {round(float(best.get('taxa_pct') or 0.0), 2)}% vs baseline {round(btx, 2)}%, Δ +{round(delta, 2)} pp)."
            )
        elif kv:
            sug = ", ".join([f"{k}={v}" for (k, v) in kv])
            tips.append(
                f"- {pref}: manter {sug} (não houve ganho estatístico sobre baseline: {round(btx, 2)}%)."
            )
        else:
            tips.append(
                f"- {pref}: manter configuração atual (sem recomendação adicional válida dentro das chaves permitidas)."
            )
    if not tips:
        tips.append("- Sem dados suficientes para recomendação; manter parâmetros atuais e coletar mais rodadas resolvidas.")
    return tips


def _params_do_rotulo(rotulo: str) -> dict[str, str]:
    pairs = re.findall(r"\b([A-Z][A-Z0-9_]{2,})\s*=\s*([^\s·,\)\]]+)", str(rotulo or ""))
    out: dict[str, str] = {}
    for k, v in pairs:
        ku = str(k).strip().upper()
        if _chave_permitida_lab(ku):
            out[ku] = str(v).strip()
    return out


def _normalizar_env_val(v: str) -> str:
    s = str(v or "").strip()
    if s.lower() in ("true", "yes", "on"):
        return "1"
    if s.lower() in ("false", "no", "off"):
        return "0"
    return s


def _sugestoes_parametros_melhorias(
    baseline: dict[str, Any],
    resultados: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Lista somente testes que superam baseline e alteram parâmetros em relação ao ambiente atual.
    """
    out: list[dict[str, Any]] = []
    for tipo in ("rua", "rodovia", "bitcoin"):
        base = baseline.get(tipo) if isinstance(baseline, dict) else None
        if not isinstance(base, dict):
            continue
        btx = float(base.get("taxa_pct") or 0.0)
        cand = [x for x in (resultados or []) if str(x.get("alvo") or "") == tipo and int(x.get("decisoes") or 0) > 0]
        cand.sort(key=lambda x: (-(float(x.get("delta_vs_baseline_pp") or 0.0)), -(float(x.get("taxa_pct") or 0.0))))
        for tr in cand:
            delta = float(tr.get("delta_vs_baseline_pp") or 0.0)
            if delta <= 0.0:
                continue
            params = _params_do_rotulo(str(tr.get("rotulo") or ""))
            if not params:
                continue
            alterados: dict[str, dict[str, str]] = {}
            for k, novo in params.items():
                atual = _normalizar_env_val(os.environ.get(k, ""))
                nv = _normalizar_env_val(novo)
                if atual != nv:
                    alterados[k] = {"atual": atual, "sugerido": nv}
            if not alterados:
                continue
            out.append(
                {
                    "tipo": tipo,
                    "taxa_baseline_pct": round(btx, 2),
                    "taxa_sugerida_pct": round(float(tr.get("taxa_pct") or 0.0), 2),
                    "delta_pp": round(delta, 2),
                    "decisoes": int(tr.get("decisoes") or 0),
                    "alteracoes": alterados,
                    "rotulo_teste": str(tr.get("rotulo") or ""),
                }
            )
            break
    return out

# ── Faixas de contexto (probabilidade do modelo no payload) — Rua / Bitcoin
_FAIXAS_PM: tuple[tuple[str, str, float, float], ...] = (
    ("muito_ate", "P(Mais) < 0,38 — favorece «Até»", 0.0, 0.38),
    ("tende_ate", "0,38 ≤ P(Mais) < 0,47", 0.38, 0.47),
    ("neutro", "0,47 ≤ P(Mais) ≤ 0,53 — zona neutra", 0.47, 0.53),
    ("tende_mais", "0,53 < P(Mais) ≤ 0,62", 0.53, 0.62),
    ("muito_mais", "P(Mais) > 0,62 — favorece «Mais de»", 0.62, 1.01),
)

_PP_TOL = 2.0  # pontos percentuais: «ranges acertivos» inclui combos a até 2 pp do melhor


def _parse_payload(raw: Any) -> Optional[dict[str, Any]]:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            o = json.loads(s)
            return o if isinstance(o, dict) else None
        except Exception:
            return None
    return None


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _blend_pm_rodovia(
    local_taxa: float,
    tax_r: Optional[float],
    n_r: int,
    peso: float,
    min_reg: int,
) -> float:
    """Espelha rodovia_ai_probability._blend_base_pm_com_regime (sem dropout)."""
    peso = max(0.0, min(1.0, float(peso)))
    min_reg = max(3, int(min_reg))
    if tax_r is None or n_r < 3:
        return float(local_taxa)
    if n_r >= min_reg:
        return peso * float(tax_r) + (1.0 - peso) * float(local_taxa)
    ramp = (n_r - 2) / max(1, min_reg - 2)
    peso_eff = peso * max(0.0, min(1.0, ramp))
    return peso_eff * float(tax_r) + (1.0 - peso_eff) * float(local_taxa)


def _hora_lin(h: int, start: int, end: int) -> bool:
    h = int(h) % 24
    s, e = int(start) % 24, int(end) % 24
    if s <= e:
        return s <= h < e
    return False


def _hora_not(h: int, start: int, end: int) -> bool:
    h = int(h) % 24
    s, e = int(start) % 24, int(end) % 24
    if s < e:
        return s <= h < e
    return h >= s or h < e


def _regime_por_janelas(
    hour_local: int,
    pmi: int,
    pmf: int,
    pti: int,
    ptf: int,
    mi: int,
    mf: int,
) -> str:
    """Espelha rodovia_ai_probability._classificar_regime_horario_rodovia com janelas explícitas."""
    h = int(hour_local) % 24
    if _hora_lin(h, pmi, pmf) or _hora_lin(h, pti, ptf):
        return "pico"
    if _hora_not(h, mi, mf):
        return "morto"
    return "transicao"


def _hora_local_rodovia(row: dict[str, Any]) -> Optional[int]:
    iso = row.get("round_opens_at")
    if not iso:
        return None
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("America/Sao_Paulo")
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.astimezone(tz).hour)
    except Exception:
        return None


def _rodovia_marge_extremo_padrao() -> float:
    try:
        return float(str(os.environ.get("RODOVIA_MARGE_LIMIAR_EXTREMO", "0.015")).replace(",", "."))
    except (TypeError, ValueError):
        return 0.015


def _rodovia_pm_from_payload(
    payload: dict[str, Any],
    peso: float,
    min_reg: int,
    marge_limiar_extremo: Optional[float] = None,
) -> Optional[float]:
    """Espelha o modelo atual da Rodovia: só taxa local + ajuste de limiar (sem regime/padrão hora)."""
    del peso, min_reg
    marge = _rodovia_marge_extremo_padrao() if marge_limiar_extremo is None else float(marge_limiar_extremo)
    ft = payload.get("fatores_temporais") if isinstance(payload.get("fatores_temporais"), dict) else {}
    pm = float(ft.get("taxa_local_mais_de") or 0.5)
    pmx = payload.get("proximo_mercado") if isinstance(payload.get("proximo_mercado"), dict) else {}
    try:
        md = int(pmx.get("mais_de") or 0)
        at = int(pmx.get("ate") or 0)
    except (TypeError, ValueError):
        md, at = 0, 0
    if md > 0 and at > 0:
        limiar = (md + at) / 2.0
        if limiar >= 120:
            pm -= marge
        elif limiar <= 70:
            pm += marge
    return _clamp01(pm)


def _pred_binary(pm: float, mais_id: Optional[int], ate_id: Optional[int], invert: bool) -> Optional[int]:
    if mais_id is None or ate_id is None:
        return None
    pma, paa = float(pm), 1.0 - float(pm)
    if invert:
        pma, paa = paa, pma
    return int(mais_id) if pma >= paa else int(ate_id)


def _selection_id_de_entrada_payload(
    p: dict[str, Any],
    mais_id: Optional[int],
    ate_id: Optional[int],
) -> Optional[int]:
    """
    Mesma regra que o SQLite (tentar_persistir_analise_*): se existe `entrada.lado`,
    o acerto oficial usa esse lado — não só o maior de P(Mais)/P(Até) após blend.
    """
    ent = p.get("entrada")
    if not isinstance(ent, dict):
        return None
    lado = str(ent.get("lado") or "").strip().lower()
    if lado == "empate":
        return None
    if lado == "mais_de" and mais_id is not None:
        try:
            return int(mais_id)
        except (TypeError, ValueError):
            return None
    if lado == "ate" and ate_id is not None:
        try:
            return int(ate_id)
        except (TypeError, ValueError):
            return None
    # Bitcoin: payload usa «sobe»/«desce»; no join vêm como opcao_mais_de_id / opcao_ate_id.
    if lado == "sobe" and mais_id is not None:
        try:
            return int(mais_id)
        except (TypeError, ValueError):
            return None
    if lado == "desce" and ate_id is not None:
        try:
            return int(ate_id)
        except (TypeError, ValueError):
            return None
    return None


def _pm_mais_de_canonical_rua(p: dict[str, Any]) -> float:
    try:
        pm = float(p.get("probabilidade_mais_de", 0.5))
    except (TypeError, ValueError):
        pm = 0.5
    ft = p.get("fatores_temporais") if isinstance(p.get("fatores_temporais"), dict) else {}
    if ft.get("inversao_rua_ativa"):
        return 1.0 - pm
    return pm


def _eval_rua_row(
    row: dict[str, Any],
    margin: float,
    invert: bool,
    *,
    env_overrides: Optional[dict[str, str]] = None,
    use_recompute_local: bool = False,
) -> Optional[bool]:
    """True=acerto, False=erro, None=abstenção (margem) ou sem dados para recompute."""
    p = _parse_payload(row.get("payload_json"))
    if not p:
        return None
    win = row.get("resultado_selection_id")
    mid = row.get("opcao_mais_de_id")
    aid = row.get("opcao_ate_id")
    pred_ent = _selection_id_de_entrada_payload(p, mid, aid)
    # Para varredura de indicadores (recompute), não usar a decisão histórica já gravada
    # no payload; avaliar o lado que sairia do P(Mais) recalculado.
    if pred_ent is not None and not use_recompute_local:
        if win is None:
            return None
        return int(pred_ent) == int(win)
    if use_recompute_local:
        ov = env_overrides if env_overrides is not None else {}
        pm_re = recomputar_probabilidade_rua_lab(p, ov)
        if pm_re is None:
            return None
        pm = float(pm_re)
    else:
        pm = _pm_mais_de_canonical_rua(p)
    if abs(pm - 0.5) < float(margin):
        return None
    pred = _pred_binary(pm, mid, aid, invert)
    if pred is None or win is None:
        return None
    return int(pred) == int(win)


def _eval_bitcoin_row(row: dict[str, Any], margin: float, invert: bool) -> Optional[bool]:
    p = _parse_payload(row.get("payload_json"))
    if not p:
        return None
    win = row.get("resultado_selection_id")
    mid = row.get("opcao_mais_de_id")
    aid = row.get("opcao_ate_id")
    pred_ent = _selection_id_de_entrada_payload(p, mid, aid)
    if pred_ent is not None:
        if win is None:
            return None
        return int(pred_ent) == int(win)
    pm = float(p.get("probabilidade_sobe") or p.get("probabilidade_mais_de") or 0.5)
    if abs(pm - 0.5) < float(margin):
        return None
    pred = _pred_binary(pm, mid, aid, invert)
    if pred is None or win is None:
        return None
    return int(pred) == int(win)


def _eval_rodovia_row(
    row: dict[str, Any],
    peso: float,
    min_reg: int,
    invert: bool,
    marge_limiar_extremo: Optional[float] = None,
) -> Optional[bool]:
    p = _parse_payload(row.get("payload_json"))
    if not p:
        return None
    win = row.get("resultado_selection_id")
    mid = row.get("opcao_mais_de_id")
    aid = row.get("opcao_ate_id")
    pred_ent = _selection_id_de_entrada_payload(p, mid, aid)
    if pred_ent is not None:
        if win is None:
            return None
        return int(pred_ent) == int(win)
    pm_raw = _rodovia_pm_from_payload(p, peso, min_reg, marge_limiar_extremo)
    if pm_raw is None:
        return None
    pred = _pred_binary(pm_raw, mid, aid, invert)
    if pred is None or win is None:
        return None
    return int(pred) == int(win)


def _rodovia_pm_from_payload_janelas(
    payload: dict[str, Any],
    row: dict[str, Any],
    peso: float,
    min_reg: int,
    janelas: tuple[int, int, int, int, int, int],
    marge_limiar_extremo: Optional[float] = None,
) -> Optional[float]:
    """Compatibilidade: o modelo atual não usa janelas de regime; ignora `janelas` e `row`."""
    del row, janelas
    return _rodovia_pm_from_payload(payload, peso, min_reg, marge_limiar_extremo)


def _eval_rodovia_row_janelas(
    row: dict[str, Any],
    janelas: tuple[int, int, int, int, int, int],
    peso: float,
    min_reg: int,
    invert: bool,
    marge_limiar_extremo: Optional[float] = None,
) -> Optional[bool]:
    p = _parse_payload(row.get("payload_json"))
    if not p:
        return None
    win = row.get("resultado_selection_id")
    mid = row.get("opcao_mais_de_id")
    aid = row.get("opcao_ate_id")
    pred_ent = _selection_id_de_entrada_payload(p, mid, aid)
    if pred_ent is not None:
        if win is None:
            return None
        return int(pred_ent) == int(win)
    pm_raw = _rodovia_pm_from_payload_janelas(p, row, peso, min_reg, janelas, marge_limiar_extremo)
    if pm_raw is None:
        return None
    pred = _pred_binary(pm_raw, mid, aid, invert)
    if pred is None or win is None:
        return None
    return int(pred) == int(win)


def _taxa_decisoes(results: list[Optional[bool]]) -> tuple[int, int, float]:
    """Conta só True/False; ignora None."""
    ok = [r for r in results if r is not None]
    if not ok:
        return 0, 0, 0.0
    certos = sum(1 for x in ok if x)
    n = len(ok)
    return certos, n, round(100.0 * certos / float(n), 2)


def _baseline_taxa(rows: list[dict[str, Any]]) -> tuple[int, int, float]:
    """Usa acerto_analise do próprio join (reproduz taxa histórica gravada)."""
    certos = sum(1 for r in rows if str(r.get("acerto_analise") or "") == "CERTO")
    erros = sum(1 for r in rows if str(r.get("acerto_analise") or "") == "ERRADO")
    n = certos + erros
    if n <= 0:
        return 0, 0, 0.0
    return certos, n, round(100.0 * certos / float(n), 2)


def _baseline_taxa_indices(rows: list[dict[str, Any]], indices: list[int]) -> tuple[int, int, float]:
    if not indices:
        return 0, 0, 0.0
    sub = [rows[i] for i in indices]
    return _baseline_taxa(sub)


def _faixa_id_pm(pm: float) -> str:
    x = float(pm)
    if x < 0.38:
        return "muito_ate"
    if x < 0.47:
        return "tende_ate"
    if x <= 0.53:
        return "neutro"
    if x <= 0.62:
        return "tende_mais"
    return "muito_mais"


def _pm_from_payload_rua(p: dict[str, Any]) -> Optional[float]:
    try:
        return float(p.get("probabilidade_mais_de", 0.5))
    except (TypeError, ValueError):
        return None


def _pm_from_payload_bitcoin(p: dict[str, Any]) -> Optional[float]:
    try:
        v = p.get("probabilidade_sobe")
        if v is None:
            v = p.get("probabilidade_mais_de")
        return float(v if v is not None else 0.5)
    except (TypeError, ValueError):
        return None


def _indices_por_faixa_pm(rows: list[dict[str, Any]], pm_key: str) -> dict[str, list[int]]:
    """pm_key: 'rua' | 'bitcoin' — agrupa índices de linhas com payload válido."""
    out: dict[str, list[int]] = {t[0]: [] for t in _FAIXAS_PM}
    getter = _pm_from_payload_rua if pm_key == "rua" else _pm_from_payload_bitcoin
    for i, r in enumerate(rows):
        p = _parse_payload(r.get("payload_json"))
        if not p:
            continue
        pm = getter(p)
        if pm is None:
            continue
        fid = _faixa_id_pm(pm)
        if fid in out:
            out[fid].append(i)
    return out


def _indices_por_regime_rodovia(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {"pico": [], "morto": [], "transicao": []}
    for i, r in enumerate(rows):
        p = _parse_payload(r.get("payload_json"))
        if not p:
            continue
        ft = p.get("fatores_temporais") if isinstance(p.get("fatores_temporais"), dict) else {}
        reg = str(ft.get("regime_horario") or "transicao").strip().lower()
        if reg not in out:
            reg = "transicao"
        out[reg].append(i)
    return out


def _grid_rua_invert_somente() -> list[tuple[float, bool]]:
    """Só RUA_INVERT (0/1): sem varrer «margem» arbitrária — não existe em ENV_DEFAULTS."""
    return [(0.0, inv) for inv in (False, True)]


def _grid_bitcoin_margem_invert() -> list[tuple[float, bool]]:
    """BITCOIN_NEUTRAL_MARGIN × BITCOIN_INVERTER_SINAL (valores em config.py)."""
    return [(float(m), inv) for m in SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS for inv in (False, True)]


def _grid_rodovia_marge_invert() -> list[tuple[float, int, bool]]:
    """RODOVIA_MARGE_LIMIAR_EXTREMO × inversão (peso/min_reg ignorados no avaliador)."""
    marges = [
        float(str(x).replace(",", ".")) for x in simulacao_lab_valores_candidatos_chave("RODOVIA_MARGE_LIMIAR_EXTREMO")
    ]
    return [(m, 0, inv) for m in marges for inv in (False, True)]


def _faixa_rotulo(faixa_id: str) -> str:
    for fid, lab, _lo, _hi in _FAIXAS_PM:
        if fid == faixa_id:
            return lab
    return faixa_id


def _melhor_e_ranges(
    resultados_combo: list[tuple[float, dict[str, Any]]],
    param_keys: list[str],
) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    """
    resultados_combo: lista (taxa_pct, params_dict com chaves margin/invert ou peso/min_reg/invert).
    Devolve melhor combo + intervalos de parâmetros numéricos dentro da tolerância _PP_TOL.
    """
    if not resultados_combo:
        return None, {}
    # Desempate estável: não comparar dicts (TypeError no Python 3 se taxas iguais).
    resultados_combo = sorted(
        resultados_combo,
        key=lambda x: (-x[0], json.dumps(x[1], sort_keys=True, default=str)),
    )
    best_tx = resultados_combo[0][0]
    quase = [(tx, p) for tx, p in resultados_combo if tx >= best_tx - _PP_TOL]
    melhor = dict(resultados_combo[0][1])
    melhor["taxa_pct"] = round(best_tx, 2)
    ranges: dict[str, Any] = {}
    for key in param_keys:
        vals = [p[key] for _tx, p in quase if key in p and isinstance(p[key], (int, float))]
        if not vals:
            continue
        if all(isinstance(v, bool) for v in [p.get(key) for _tx, p in quase]):
            continue
        nums = [float(v) for v in vals if isinstance(v, (int, float))]
        if nums:
            ranges[key] = {
                "min": round(min(nums), 4),
                "max": round(max(nums), 4),
                "criterio": f"combinações a até {_PP_TOL:g} pp do melhor",
            }
    # inversão: maioria entre os «quase ótimos»
    invs = [bool(p.get("invert")) for _tx, p in quase if "invert" in p]
    if invs:
        t_count = sum(1 for x in invs if x)
        f_count = len(invs) - t_count
        ranges["invert"] = {
            "maioria": True if t_count > f_count else False if f_count > t_count else None,
            "com_true": t_count,
            "com_false": f_count,
        }
    return melhor, ranges


def _analise_faixas_rua_bitcoin(
    rows: list[dict[str, Any]],
    tipo: str,
    grid: list[tuple[float, bool]],
    indices_por_faixa: dict[str, list[int]],
) -> tuple[list[dict[str, Any]], list[str]]:
    eval_fn = _eval_rua_row if tipo == "rua" else _eval_bitcoin_row
    out: list[dict[str, Any]] = []
    for fid, _lab, _lo, _hi in _FAIXAS_PM:
        idx = indices_por_faixa.get(fid) or []
        _bc, b_n, b_tx = _baseline_taxa_indices(rows, idx)
        bloco: dict[str, Any] = {
            "faixa_id": fid,
            "rotulo_contexto": _faixa_rotulo(fid),
            "n_linhas_faixa": len(idx),
            "baseline_historico_pct": b_tx,
            "baseline_decisoes": b_n,
        }
        if len(idx) < 5:
            bloco["aviso"] = "Amostra pequena nesta faixa (<5 linhas com payload); interpretar com cautela."
        if not idx:
            bloco["melhor"] = None
            bloco["ranges_acertivos"] = {}
            bloco["n_combos_avaliados"] = 0
            out.append(bloco)
            continue
        combos: list[tuple[float, dict[str, Any]]] = []
        for margin, invert in grid:
            rs = [eval_fn(rows[i], margin, invert) for i in idx]
            _c, n, tx = _taxa_decisoes(rs)
            if n <= 0:
                continue
            combos.append((float(tx), {"margin": margin, "invert": invert, "decisoes": n}))
        melhor, ranges = _melhor_e_ranges(combos, ["margin"])
        if melhor:
            melhor["delta_vs_baseline_pp"] = round(float(melhor["taxa_pct"]) - float(b_tx), 2)
        bloco["melhor"] = melhor
        bloco["ranges_acertivos"] = ranges
        bloco["n_combos_avaliados"] = len(combos)
        out.append(bloco)
    insights = _insights_faixas_pm(out, tipo)
    return out, insights


def _analise_faixas_rodovia(
    rows: list[dict[str, Any]],
    grid: list[tuple[float, int, bool]],
    indices_por_regime: dict[str, list[int]],
) -> tuple[list[dict[str, Any]], list[str]]:
    labels = {
        "pico": "Regime «pico» (payload)",
        "morto": "Regime «morto» (payload)",
        "transicao": "Regime «transição» (payload)",
    }
    out: list[dict[str, Any]] = []
    for reg in ("pico", "morto", "transicao"):
        idx = indices_por_regime.get(reg) or []
        _bc, b_n, b_tx = _baseline_taxa_indices(rows, idx)
        bloco: dict[str, Any] = {
            "faixa_id": reg,
            "rotulo_contexto": labels.get(reg, reg),
            "n_linhas_faixa": len(idx),
            "baseline_historico_pct": b_tx,
            "baseline_decisoes": b_n,
        }
        if len(idx) < 5:
            bloco["aviso"] = "Amostra pequena nesta faixa (<5 linhas com payload); interpretar com cautela."
        if not idx:
            bloco["melhor"] = None
            bloco["ranges_acertivos"] = {}
            bloco["n_combos_avaliados"] = 0
            out.append(bloco)
            continue
        combos: list[tuple[float, dict[str, Any]]] = []
        for marge, _min_reg, invert in grid:
            rs = [_eval_rodovia_row(rows[i], 0.0, 0, invert, marge) for i in idx]
            _c, n, tx = _taxa_decisoes(rs)
            if n <= 0:
                continue
            combos.append(
                (float(tx), {"marge_limiar_extremo": marge, "invert": invert, "decisoes": n})
            )
        melhor, ranges = _melhor_e_ranges(combos, ["marge_limiar_extremo"])
        if melhor:
            melhor["taxa_pct"] = round(float(melhor.get("taxa_pct", 0)), 2)
            melhor["delta_vs_baseline_pp"] = round(float(melhor["taxa_pct"]) - float(b_tx), 2)
        bloco["melhor"] = melhor
        bloco["ranges_acertivos"] = ranges
        bloco["n_combos_avaliados"] = len(combos)
        out.append(bloco)
    insights = _insights_faixas_rodovia(out)
    return out, insights


def _insights_faixas_pm(faixas: list[dict[str, Any]], tipo: str) -> list[str]:
    """Heurísticas opcionais (só Bitcoin varre BITCOIN_NEUTRAL_MARGIN)."""
    insights: list[str] = []
    if tipo != "bitcoin":
        return insights
    by_id = {x["faixa_id"]: x for x in faixas}
    n = by_id.get("neutro")
    a = by_id.get("muito_ate")
    m = by_id.get("muito_mais")
    if (
        n
        and n.get("melhor")
        and a
        and a.get("melhor")
        and isinstance(n["melhor"].get("margin"), (int, float))
        and isinstance(a["melhor"].get("margin"), (int, float))
    ):
        if float(n["melhor"]["margin"]) > float(a["melhor"]["margin"]) + 0.02:
            insights.append(
                f"[{tipo}] Na zona neutra, BITCOIN_NEUTRAL_MARGIN mais alto pode superar faixas «muito_ate» "
                f"(menos apostas em zona cinzenta)."
            )
    if (
        m
        and m.get("melhor")
        and n
        and n.get("melhor")
        and isinstance(m["melhor"].get("margin"), (int, float))
        and isinstance(n["melhor"].get("margin"), (int, float))
    ):
        if float(m["melhor"]["margin"]) > float(n["melhor"]["margin"]) + 0.02:
            insights.append(
                f"[{tipo}] Com P(Sobe) alto, pode compensar margem maior que na zona neutra."
            )
    return insights


def _insights_faixas_rodovia(faixas: list[dict[str, Any]]) -> list[str]:
    del faixas
    return []


def _merge_insights(*lists: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for L in lists:
        for s in L:
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _build_trial_definitions() -> list[dict[str, Any]]:
    """Combinações alinhadas a `config.py` (SIMULACAO_LAB_* e ENV_DEFAULTS)."""
    out: list[dict[str, Any]] = []
    for invert in (False, True):
        out.append(
            {
                "id": f"rua_inv{int(invert)}",
                "alvo": "rua",
                "rotulo": f"Rua · RUA_INVERT={'1' if invert else '0'} (contrafactual sobre payload gravado)",
                "margin": 0.0,
                "invert": invert,
            }
        )
    for marge_s in simulacao_lab_valores_candidatos_chave("RODOVIA_MARGE_LIMIAR_EXTREMO"):
        marge = float(str(marge_s).replace(",", "."))
        for invert in (False, True):
            mid = str(marge_s).replace(".", "p")
            out.append(
                {
                    "id": f"rod_marge_{mid}_inv{int(invert)}",
                    "alvo": "rodovia",
                    "rotulo": (
                        f"Rodovia · RODOVIA_MARGE_LIMIAR_EXTREMO={marge_s} · "
                        f"RODOVIA_INVERTER_PARAMETROS={'1' if invert else '0'}"
                    ),
                    "marge_limiar": marge,
                    "peso_regime": 0.0,
                    "min_reg": 0,
                    "invert": invert,
                }
            )
    for margin in SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS:
        for invert in (False, True):
            mid = str(margin).replace(".", "p")
            out.append(
                {
                    "id": f"btc_m{mid}_inv{int(invert)}",
                    "alvo": "bitcoin",
                    "rotulo": (
                        f"Bitcoin · BITCOIN_NEUTRAL_MARGIN={margin} · "
                        f"BITCOIN_INVERTER_SINAL={'1' if invert else '0'}"
                    ),
                    "margin": float(margin),
                    "invert": invert,
                }
            )
    return out


async def _relatorio_ia_pt(
    baseline: dict[str, Any],
    trials_out: list[dict[str, Any]],
    faixas_por_tipo: Optional[dict[str, Any]] = None,
    insights_correlacao: Optional[list[str]] = None,
    varredura_indicadores: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    system = (
        "Você é analista de sistemas de previsão (hub Previsao.io). Recebe resultados de simulação OFFLINE sobre "
        "histórico já resolvido. IMPORTANTE: só podes sugerir alterações com chaves que existam em config.py "
        "(ENV_DEFAULTS) — por exemplo RUA_INVERT, BITCOIN_NEUTRAL_MARGIN, BITCOIN_INVERTER_SINAL, "
        "RODOVIA_INVERTER_PARAMETROS, RODOVIA_MARGE_LIMIAR_EXTREMO e parâmetros RUA_FR_* listados em "
        "varredura_indicadores. Não inventes parâmetros nem «margens» genéricas sem chave.\n"
        "Há análise por FAIXAS de contexto (probabilidade no payload; Rodovia por regime pico/morto/transição) "
        "e varredura_indicadores (um parâmetro de cada vez).\n"
        "Nada disto foi aplicado em produção.\n\n"
        "Gera relatório em português do Brasil:\n"
        "- Resumo executivo (4–6 frases).\n"
        "- Secção por tipo (Rua, Rodovia, Bitcoin): testes globais, faixas/contextos e **varredura por indicador**.\n"
        "- Lista curta CHAVE=valor só para chaves acima, se os dados sustentarem.\n"
        "- Riscos (sobre-ajuste, amostra pequena).\n"
        "Não inventes percentagens que não apareçam no JSON."
    )
    payload_user: dict[str, Any] = {
        "baseline_historico_gravado": baseline,
        "trials": trials_out[:40],
        "nota": "delta_pp = diferença de taxa em pontos percentuais vs baseline do mesmo tipo.",
    }
    if faixas_por_tipo:
        payload_user["faixas_por_tipo"] = faixas_por_tipo
    if insights_correlacao:
        payload_user["insights_correlacao"] = insights_correlacao
    if varredura_indicadores:
        payload_user["varredura_indicadores"] = varredura_indicadores
    user = json.dumps(payload_user, ensure_ascii=False, indent=2)
    texto, motivo = await _chat_local(system, user)
    texto = _filtrar_relatorio_ia(texto or "")
    sugeridas = _sugestoes_deterministicas(baseline, trials_out)
    bloco_sug = "## Sugestões Objetivas (LAB)\n" + "\n".join(sugeridas)
    if texto:
        texto = (texto.rstrip() + "\n\n" + bloco_sug).strip()
    else:
        texto = bloco_sug
    fonte = "ia_local" if texto else "sem_ia"
    if not texto:
        texto = (
            "Relatório automático indisponível (IA local). "
            "Veja a tabela de testes abaixo."
        )
        if motivo:
            texto += " Motivo: " + str(motivo) + "."
    return {"texto": texto, "fonte": fonte}


def _varredura_indicadores_rua(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Um indicador de cada vez: recomputa o modelo local a partir de pm_laplace + fatores_temporais.
    Baseline desta secção = mesmo histórico com parâmetros atuais do processo (ENV + overrides vazios).
    """
    inv = _normalizar_env_val(os.environ.get("RUA_INVERT", "0")) == "1"
    rs_base = [
        _eval_rua_row(r, 0.0, inv, env_overrides={}, use_recompute_local=True) for r in rows
    ]
    _c0, n0, tx0 = _taxa_decisoes(rs_base)
    recomputadas = 0
    com_pm_laplace = 0
    for r in rows:
        p = _parse_payload(r.get("payload_json"))
        if not p:
            continue
        if p.get("pm_laplace_pre_ensemble") is not None:
            com_pm_laplace += 1
        elif isinstance(p.get("fallback_estatistico"), dict):
            if p["fallback_estatistico"].get("pm_laplace_pre_ensemble") is not None:
                com_pm_laplace += 1
        if recomputar_probabilidade_rua_lab(p, {}) is not None:
            recomputadas += 1
    por_chave: list[dict[str, Any]] = []
    for chave in SIMULACAO_LAB_RUA_CHAVES_INDICADORES:
        candidatos = simulacao_lab_valores_candidatos_chave(chave)
        linhas_cand: list[dict[str, Any]] = []
        melhor: Optional[dict[str, Any]] = None
        pior: Optional[dict[str, Any]] = None
        for val in candidatos:
            ov = {chave: val}
            rs = [
                _eval_rua_row(r, 0.0, inv, env_overrides=ov, use_recompute_local=True)
                for r in rows
            ]
            c, n, tx = _taxa_decisoes(rs)
            delta = round(tx - tx0, 2) if n > 0 else None
            mudancas = sum(
                1
                for i in range(min(len(rs_base), len(rs)))
                if rs_base[i] is not None and rs[i] is not None and bool(rs_base[i]) != bool(rs[i])
            )
            bloco = {
                "valor": val,
                "certos": c,
                "decisoes": n,
                "taxa_pct": tx,
                "delta_vs_baseline_local_pp": delta,
                "mudancas_vs_baseline": mudancas,
            }
            linhas_cand.append(bloco)
            if n > 0 and (melhor is None or tx > float(melhor.get("taxa_pct") or 0)):
                melhor = dict(bloco)
            if n > 0 and (pior is None or tx < float(pior.get("taxa_pct") or 0)):
                pior = dict(bloco)
        com_dec = [x for x in linhas_cand if int(x.get("decisoes") or 0) > 0]
        if melhor is None and com_dec:
            melhor = max(com_dec, key=lambda x: float(x.get("taxa_pct") or 0.0))
        if pior is None and com_dec:
            pior = min(com_dec, key=lambda x: float(x.get("taxa_pct") or 0.0))
        por_chave.append(
            {
                "chave": chave,
                "candidatos": linhas_cand,
                "melhor": melhor,
                "pior": pior,
                "resumo_execucao": {
                    "n_candidatos": len(linhas_cand),
                    "n_com_decisao": sum(1 for x in linhas_cand if int(x.get("decisoes") or 0) > 0),
                    "houve_impacto": any(int(x.get("mudancas_vs_baseline") or 0) > 0 for x in linhas_cand),
                },
                # Campos planos para a UI (evita colunas vazias se o cliente não ler objetos aninhados)
                "delta_melhor_pp": (melhor or {}).get("delta_vs_baseline_local_pp"),
                "delta_pior_pp": (pior or {}).get("delta_vs_baseline_local_pp"),
                "mudancas_no_melhor": (melhor or {}).get("mudancas_vs_baseline"),
                "n_candidatos": len(linhas_cand),
            }
        )
    return {
        "baseline_modelo_local": {"decisoes": n0, "taxa_pct": tx0},
        "linhas_com_pm_laplace": com_pm_laplace,
        "linhas_recomputadas": recomputadas,
        "linhas_total": len(rows),
        "nota": (
            "Prioriza `pm_laplace_pre_ensemble` + `fatores_temporais` quando disponíveis. "
            "Para payloads antigos sem laplace, usa fallback (`fallback_estatistico.probabilidade_mais_de` "
            "ou `probabilidade_mais_de` canónica) para permitir teste histórico amplo. "
            "Não inclui blend IA nem RUA_BLEND_*."
        ),
        "por_indicador": por_chave,
        "todos_indicadores_testados": len(por_chave) == len(SIMULACAO_LAB_RUA_CHAVES_INDICADORES),
    }


def _varredura_indicadores_rodovia(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inv = _normalizar_env_val(os.environ.get("RODOVIA_INVERTER_PARAMETROS", "0")) == "1"
    try:
        peso0 = float(str(os.environ.get("RODOVIA_PESO_TAXA_REGIME", "0.425")).replace(",", "."))
    except (TypeError, ValueError):
        peso0 = 0.425
    try:
        min0 = int(os.environ.get("RODOVIA_REGIME_MIN_AMOSTRAS", "10"))
    except (TypeError, ValueError):
        min0 = 10
    rs_base = [_eval_rodovia_row(r, peso0, min0, inv, None) for r in rows]
    _c0, n0, tx0 = _taxa_decisoes(rs_base)
    por_chave: list[dict[str, Any]] = []
    for chave in SIMULACAO_LAB_RODOVIA_CHAVES_INDICADORES:
        candidatos = simulacao_lab_valores_candidatos_chave(chave)
        linhas_cand: list[dict[str, Any]] = []
        melhor: Optional[dict[str, Any]] = None
        pior: Optional[dict[str, Any]] = None
        for val in candidatos:
            peso = peso0
            min_reg = min0
            marge: Optional[float] = None
            if chave == "RODOVIA_MARGE_LIMIAR_EXTREMO":
                marge = float(str(val).replace(",", "."))
            rs = [_eval_rodovia_row(r, peso, min_reg, inv, marge) for r in rows]
            c, n, tx = _taxa_decisoes(rs)
            delta = round(tx - tx0, 2) if n > 0 else None
            mudancas = sum(
                1
                for i in range(min(len(rs_base), len(rs)))
                if rs_base[i] is not None and rs[i] is not None and bool(rs_base[i]) != bool(rs[i])
            )
            bloco = {
                "valor": val,
                "certos": c,
                "decisoes": n,
                "taxa_pct": tx,
                "delta_vs_baseline_local_pp": delta,
                "mudancas_vs_baseline": mudancas,
            }
            linhas_cand.append(bloco)
            if n > 0 and (melhor is None or tx > float(melhor.get("taxa_pct") or 0)):
                melhor = dict(bloco)
            if n > 0 and (pior is None or tx < float(pior.get("taxa_pct") or 0)):
                pior = dict(bloco)
        com_dec = [x for x in linhas_cand if int(x.get("decisoes") or 0) > 0]
        if melhor is None and com_dec:
            melhor = max(com_dec, key=lambda x: float(x.get("taxa_pct") or 0.0))
        if pior is None and com_dec:
            pior = min(com_dec, key=lambda x: float(x.get("taxa_pct") or 0.0))
        por_chave.append(
            {
                "chave": chave,
                "candidatos": linhas_cand,
                "melhor": melhor,
                "pior": pior,
                "resumo_execucao": {
                    "n_candidatos": len(linhas_cand),
                    "n_com_decisao": sum(1 for x in linhas_cand if int(x.get("decisoes") or 0) > 0),
                    "houve_impacto": any(int(x.get("mudancas_vs_baseline") or 0) > 0 for x in linhas_cand),
                },
                "delta_melhor_pp": (melhor or {}).get("delta_vs_baseline_local_pp"),
                "delta_pior_pp": (pior or {}).get("delta_vs_baseline_local_pp"),
                "mudancas_no_melhor": (melhor or {}).get("mudancas_vs_baseline"),
                "n_candidatos": len(linhas_cand),
            }
        )
    return {
        "baseline_env_atual": {"decisoes": n0, "taxa_pct": tx0},
        "linhas_total": len(rows),
        "nota": (
            "Contrafactual sobre payload (taxa local + regime + marge de limiar extremo). "
            "Um parâmetro alterado por vez; restantes = ENV atual."
        ),
        "por_indicador": por_chave,
        "todos_indicadores_testados": len(por_chave) == len(SIMULACAO_LAB_RODOVIA_CHAVES_INDICADORES),
    }


def _varredura_indicadores_bitcoin(rows: list[dict[str, Any]]) -> dict[str, Any]:
    inv = _normalizar_env_val(os.environ.get("BITCOIN_INVERTER_SINAL", "0")) == "1"
    try:
        m0 = float(str(os.environ.get("BITCOIN_NEUTRAL_MARGIN", "0.015")).replace(",", "."))
    except (TypeError, ValueError):
        m0 = 0.015
    rs_base = [_eval_bitcoin_row(r, m0, inv) for r in rows]
    _c0, n0, tx0 = _taxa_decisoes(rs_base)
    por_chave: list[dict[str, Any]] = []
    for chave in SIMULACAO_LAB_BITCOIN_CHAVES_INDICADORES:
        candidatos = simulacao_lab_valores_candidatos_chave(chave)
        linhas_cand: list[dict[str, Any]] = []
        melhor: Optional[dict[str, Any]] = None
        pior: Optional[dict[str, Any]] = None
        for val in candidatos:
            margin = float(str(val).replace(",", "."))
            rs = [_eval_bitcoin_row(r, margin, inv) for r in rows]
            c, n, tx = _taxa_decisoes(rs)
            delta = round(tx - tx0, 2) if n > 0 else None
            mudancas = sum(
                1
                for i in range(min(len(rs_base), len(rs)))
                if rs_base[i] is not None and rs[i] is not None and bool(rs_base[i]) != bool(rs[i])
            )
            bloco = {
                "valor": val,
                "certos": c,
                "decisoes": n,
                "taxa_pct": tx,
                "delta_vs_baseline_local_pp": delta,
                "mudancas_vs_baseline": mudancas,
            }
            linhas_cand.append(bloco)
            if n > 0 and (melhor is None or tx > float(melhor.get("taxa_pct") or 0)):
                melhor = dict(bloco)
            if n > 0 and (pior is None or tx < float(pior.get("taxa_pct") or 0)):
                pior = dict(bloco)
        com_dec = [x for x in linhas_cand if int(x.get("decisoes") or 0) > 0]
        if melhor is None and com_dec:
            melhor = max(com_dec, key=lambda x: float(x.get("taxa_pct") or 0.0))
        if pior is None and com_dec:
            pior = min(com_dec, key=lambda x: float(x.get("taxa_pct") or 0.0))
        por_chave.append(
            {
                "chave": chave,
                "candidatos": linhas_cand,
                "melhor": melhor,
                "pior": pior,
                "resumo_execucao": {
                    "n_candidatos": len(linhas_cand),
                    "n_com_decisao": sum(1 for x in linhas_cand if int(x.get("decisoes") or 0) > 0),
                    "houve_impacto": any(int(x.get("mudancas_vs_baseline") or 0) > 0 for x in linhas_cand),
                },
                "delta_melhor_pp": (melhor or {}).get("delta_vs_baseline_local_pp"),
                "delta_pior_pp": (pior or {}).get("delta_vs_baseline_local_pp"),
                "mudancas_no_melhor": (melhor or {}).get("mudancas_vs_baseline"),
                "n_candidatos": len(linhas_cand),
            }
        )
    return {
        "baseline_env_atual": {"decisoes": n0, "taxa_pct": tx0},
        "linhas_total": len(rows),
        "nota": "Apenas BITCOIN_NEUTRAL_MARGIN varre valores; inversão fixa ao BITCOIN_INVERTER_SINAL do ambiente.",
        "por_indicador": por_chave,
        "todos_indicadores_testados": len(por_chave) == len(SIMULACAO_LAB_BITCOIN_CHAVES_INDICADORES),
    }


def _tipos_lab(mercado: Optional[str]) -> tuple[frozenset[str], Optional[str]]:
    """
    Mercado único: rua | rodovia | bitcoin. None / vazio / «todos» = os três.
    Devolve (conjunto, etiqueta JSON ou None se todos).
    """
    if mercado is None:
        return frozenset({"rua", "rodovia", "bitcoin"}), None
    m = str(mercado).strip().lower()
    if not m or m in ("todos", "all", "*"):
        return frozenset({"rua", "rodovia", "bitcoin"}), None
    if m in ("rua", "rodovia", "bitcoin"):
        return frozenset({m}), m
    return frozenset({"rua", "rodovia", "bitcoin"}), None


async def executar_laboratorio(
    *,
    limite_por_tipo: int = 350,
    com_relatorio_ia: bool = True,
    mercado: Optional[str] = None,
) -> dict[str, Any]:
    run_started = datetime.now(timezone.utc)
    execution_id = f"lab_{int(run_started.timestamp() * 1000)}"
    lim = max(20, min(int(limite_por_tipo), 800))
    tipos, mercado_sel = _tipos_lab(mercado)

    rows_rua = await db.listar_analises_resolvidas_lab("rua", lim) if "rua" in tipos else []
    rows_ro = await db.listar_analises_resolvidas_lab("rodovia", lim) if "rodovia" in tipos else []
    rows_bt = await db.listar_analises_resolvidas_lab("bitcoin", lim) if "bitcoin" in tipos else []

    def _bd(rows: list[dict[str, Any]]) -> dict[str, Any]:
        c, n, t = _baseline_taxa(rows)
        return {"certos": c, "decisoes": n, "taxa_pct": t}

    baseline: dict[str, Any] = {}
    if "rua" in tipos:
        baseline["rua"] = _bd(rows_rua)
    if "rodovia" in tipos:
        baseline["rodovia"] = _bd(rows_ro)
    if "bitcoin" in tipos:
        baseline["bitcoin"] = _bd(rows_bt)

    trials_meta = [tr for tr in _build_trial_definitions() if tr["alvo"] in tipos]
    resultados: list[dict[str, Any]] = []

    for tr in trials_meta:
        alvo = tr["alvo"]
        if alvo == "rua":
            rs = [
                _eval_rua_row(r, float(tr["margin"]), bool(tr["invert"]))
                for r in rows_rua
            ]
        elif alvo == "rodovia":
            marge = float(tr.get("marge_limiar") or _rodovia_marge_extremo_padrao())
            rs = [
                _eval_rodovia_row(r, 0.0, 0, bool(tr["invert"]), marge)
                for r in rows_ro
            ]
        else:
            rs = [
                _eval_bitcoin_row(r, float(tr["margin"]), bool(tr["invert"]))
                for r in rows_bt
            ]
        c, n, tx = _taxa_decisoes(rs)
        btx = float(baseline[alvo]["taxa_pct"] or 0)
        delta = round(tx - btx, 2) if n > 0 else None
        resultados.append(
            {
                "id": tr["id"],
                "alvo": alvo,
                "rotulo": tr["rotulo"],
                "certos": c,
                "decisoes": n,
                "taxa_pct": tx,
                "baseline_taxa_pct": baseline[alvo]["taxa_pct"],
                "delta_vs_baseline_pp": delta,
            }
        )

    melhores: dict[str, Any] = {}
    for tipo in sorted(tipos):
        cand = [x for x in resultados if x["alvo"] == tipo and x["decisoes"] > 0]
        cand.sort(key=lambda x: (-(x["taxa_pct"] or 0), -(x["decisoes"] or 0)))
        melhores[tipo] = cand[0] if cand else None

    grid_rua = _grid_rua_invert_somente()
    grid_btc = _grid_bitcoin_margem_invert()
    grid_ro = _grid_rodovia_marge_invert()
    faixas_por_tipo: dict[str, Any] = {}
    ins_parts: list[list[str]] = []

    if "rua" in tipos:
        idx_rua = _indices_por_faixa_pm(rows_rua, "rua")
        faixas_rua, ins_rua = _analise_faixas_rua_bitcoin(rows_rua, "rua", grid_rua, idx_rua)
        faixas_por_tipo["rua"] = faixas_rua
        ins_parts.append(ins_rua)
    if "bitcoin" in tipos:
        idx_btc = _indices_por_faixa_pm(rows_bt, "bitcoin")
        faixas_btc, ins_btc = _analise_faixas_rua_bitcoin(rows_bt, "bitcoin", grid_btc, idx_btc)
        faixas_por_tipo["bitcoin"] = faixas_btc
        ins_parts.append(ins_btc)
    if "rodovia" in tipos:
        idx_ro = _indices_por_regime_rodovia(rows_ro)
        faixas_ro, ins_ro = _analise_faixas_rodovia(rows_ro, grid_ro, idx_ro)
        faixas_por_tipo["rodovia"] = faixas_ro
        ins_parts.append(ins_ro)

    insights_corr = _merge_insights(*ins_parts) if ins_parts else []

    varredura_indicadores: dict[str, Any] = {}
    if "rua" in tipos and rows_rua:
        varredura_indicadores["rua"] = _varredura_indicadores_rua(rows_rua)
    if "rodovia" in tipos and rows_ro:
        varredura_indicadores["rodovia"] = _varredura_indicadores_rodovia(rows_ro)
    if "bitcoin" in tipos and rows_bt:
        varredura_indicadores["bitcoin"] = _varredura_indicadores_bitcoin(rows_bt)

    amostras: dict[str, int] = {}
    if "rua" in tipos:
        amostras["rua"] = len(rows_rua)
    if "rodovia" in tipos:
        amostras["rodovia"] = len(rows_ro)
    if "bitcoin" in tipos:
        amostras["bitcoin"] = len(rows_bt)

    aviso_base = (
        "Esta simulação não altera a produção. Apenas parâmetros existentes no config.py/.env "
        "são testados aqui. Parâmetros que exigem nova geração de análise (ex.: RUA_BLEND_* e HUB_DROPOUT_*) "
        "não entram nesta simulação. A secção «varredura_indicadores» testa um indicador de cada vez "
        "(Rua: modelo local com pm_laplace gravado; Rodovia/Bitcoin: contrafactual sobre payload)."
    )
    if mercado_sel:
        aviso_base += f" Mercado selecionado: {mercado_sel.upper()} (só este tipo)."

    out: dict[str, Any] = {
        "ok": True,
        "execution_id": execution_id,
        "executado_em_utc": run_started.isoformat(),
        "modo": "laboratorio_offline",
        "mercado_selecionado": mercado_sel,
        "aviso": aviso_base,
        "parametros_configuraveis": simulacao_lab_documentacao_parametros(),
        "amostras": amostras,
        "baseline": baseline,
        "trials": resultados,
        "melhores_por_tipo": melhores,
        "grade_faixas": {
            "descricao": (
                "Parâmetros testados (somente os que já existem): Rua = RUA_INVERT; "
                "Bitcoin = BITCOIN_NEUTRAL_MARGIN + BITCOIN_INVERTER_SINAL; "
                "Rodovia = RODOVIA_MARGE_LIMIAR_EXTREMO + RODOVIA_INVERTER_PARAMETROS. "
                "As faixas de contexto agrupam o histórico para facilitar a leitura."
            ),
            "rua": {"chaves": ["RUA_INVERT"], "combo": "invert × (margem fixa 0 no offline)"},
            "bitcoin": {
                "chaves": ["BITCOIN_NEUTRAL_MARGIN", "BITCOIN_INVERTER_SINAL"],
                "margens": list(SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS),
            },
            "rodovia": {
                "chaves": [
                    "RODOVIA_MARGE_LIMIAR_EXTREMO",
                    "RODOVIA_INVERTER_PARAMETROS",
                ],
                "marges": [str(x) for x in simulacao_lab_valores_candidatos_chave("RODOVIA_MARGE_LIMIAR_EXTREMO")],
            },
            "faixas_contexto_rua_bitcoin": [
                {"id": t[0], "rotulo": t[1]} for t in _FAIXAS_PM
            ],
            "faixas_contexto_rodovia": ["pico", "morto", "transicao"],
            "ranges_acertivos_tol_pp": _PP_TOL,
        },
        "faixas_por_tipo": faixas_por_tipo,
        "insights_correlacao": insights_corr,
        "varredura_indicadores": varredura_indicadores,
    }
    out["sugestoes_parametros"] = _sugestoes_parametros_melhorias(baseline, resultados)

    if com_relatorio_ia:
        rep = await _relatorio_ia_pt(
            dict(baseline),
            resultados,
            faixas_por_tipo=out["faixas_por_tipo"],
            insights_correlacao=out["insights_correlacao"],
            varredura_indicadores=varredura_indicadores,
        )
        out["relatorio_ia"] = rep["texto"]
        out["relatorio_fonte"] = rep["fonte"]
    else:
        out["relatorio_ia"] = None
        out["relatorio_fonte"] = None

    return out
