"""
Indicadores técnicos sobre séries de rodadas Rua (contagem final e lados vencedores).

Usado por `rua_ai_probability._fallback_estatistico` para um ajuste fino de P(Mais)
antes do filtro FR. Não importa `rua_ai_probability` (evita ciclo de imports).
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

# Pesos default (soma ≈ 1); sobrescreve por ENV RUA_IND_PESO_<NOME>
_DEFAULT_WEIGHTS: dict[str, float] = {
    "streak": 0.25,
    "zscore": 0.20,
    "rsi": 0.15,
    "medias": 0.12,
    "bollinger": 0.10,
    "momentum": 0.08,
    "duracao": 0.05,
    "taxa_norm": 0.05,
}


def _env_float(key: str, default: float) -> float:
    try:
        return float(str(os.environ.get(key, str(default))).replace(",", "."))
    except (TypeError, ValueError):
        return default


def _env_truthy(key: str, default: str = "1") -> bool:
    v = (os.environ.get(key) or default).strip().lower()
    return v not in {"0", "false", "no", "off"}


def _parse_iso_dt(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _valor_numerico_rodada_row(r: dict[str, Any]) -> Optional[float]:
    """Espelha a lógica de `rua_ai_probability._valor_numerico_rodada` sem import."""
    cf = r.get("contagem_final")
    if cf is not None and cf != "":
        try:
            return float(cf)
        except (TypeError, ValueError):
            pass
    lab = (r.get("resultado_label") or "").strip()

    def _lado(s: Optional[str]) -> Optional[str]:
        if not s:
            return None
        x = s.strip().lower()
        if re.search(r"mais\s+de", x) or (x.startswith("mais") and "de" in x):
            return "mais_de"
        if re.search(r"at[eé]", x):
            return "ate"
        return None

    def _inteiro(txt: Optional[str]) -> Optional[int]:
        if not txt:
            return None
        m = re.search(r"(\d{1,4})", str(txt))
        if not m:
            return None
        try:
            return int(m.group(1))
        except ValueError:
            return None

    if lab:
        m = re.search(r"mais\s+de\s+(\d{1,4})", lab, re.I)
        if m:
            return float(int(m.group(1)) + 1)
        m = re.search(r"at[eé]\s+(\d{1,4})", lab, re.I)
        if m:
            return float(int(m.group(1)))
    side = _lado(lab or None)
    n_mais = _inteiro(r.get("opcao_mais_de_label"))
    n_ate = _inteiro(r.get("opcao_ate_label"))
    if side == "mais_de" and n_mais is not None:
        return float(n_mais + 1)
    if side == "ate" and n_ate is not None:
        return float(n_ate)
    return None


def _lado_vencedor_label(r: dict[str, Any]) -> Optional[str]:
    lab = (r.get("resultado_label") or "").strip()
    if not lab:
        return None
    s = lab.lower()
    if re.search(r"mais\s+de", s) or (s.startswith("mais") and "de" in s):
        return "mais_de"
    if re.search(r"at[eé]", s):
        return "ate"
    return None


def _duracao_segundos(r: dict[str, Any]) -> Optional[float]:
    abre = _parse_iso_dt(r.get("round_opens_at"))
    fecha = _parse_iso_dt(r.get("resolved_at") or r.get("round_closes_at"))
    if abre is None or fecha is None:
        return None
    sec = (fecha - abre).total_seconds()
    if sec <= 0:
        return None
    return float(sec)


def _calc_sma(valores: list[float], periodo: int) -> float:
    if not valores:
        return 0.0
    if len(valores) < periodo:
        return float(np.mean(valores))
    return float(np.mean(valores[-periodo:]))


def _calc_ema(valores: list[float], periodo: int) -> float:
    if not valores:
        return 0.0
    alpha = 2.0 / (periodo + 1)
    ema = float(valores[0])
    for val in valores[1:]:
        ema = alpha * float(val) + (1.0 - alpha) * ema
    return ema


def _calc_rsi(valores: list[float], periodo: int = 14) -> float:
    if len(valores) < periodo + 1:
        return 50.0
    arr = np.array(valores[-(periodo + 1) :], dtype=float)
    diffs = np.diff(arr)
    ganhos = np.where(diffs > 0, diffs, 0.0)
    perdas = np.where(diffs < 0, -diffs, 0.0)
    media_ganhos = float(np.mean(ganhos)) if len(ganhos) else 0.0
    media_perdas = float(np.mean(perdas)) if len(perdas) else 0.0
    if media_perdas < 1e-12:
        media_perdas = 1e-12
    rs = media_ganhos / media_perdas
    return float(100.0 - (100.0 / (1.0 + rs)))


def _sinal_rsi_dict(valores: list[float]) -> dict[str, Any]:
    rsi = _calc_rsi(valores, 14)
    if rsi > 70:
        return {"rsi": round(rsi, 2), "sinal": "ATE", "motivo": "sobrecomprado"}
    if rsi < 30:
        return {"rsi": round(rsi, 2), "sinal": "MAIS_DE", "motivo": "sobrevendido"}
    return {"rsi": round(rsi, 2), "sinal": "NEUTRO", "motivo": "zona_neutra"}


def _streak_desde_novo(rows_newest_first: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows_newest_first:
        return {"streak": 0, "direcao": None, "reversao_esperada": False, "sinal_sugerido": "NEUTRO"}

    streak = 0
    direcao_atual: Optional[str] = None
    for r in rows_newest_first:
        lado = _lado_vencedor_label(r)
        if lado not in ("mais_de", "ate"):
            continue
        if direcao_atual is None:
            direcao_atual = lado
            streak = 1
        elif lado == direcao_atual:
            streak += 1
        else:
            break

    prob_rev = {1: 0.50, 2: 0.52, 3: 0.60, 4: 0.68, 5: 0.75, 6: 0.82, 7: 0.88}.get(
        streak, 0.92 if streak >= 8 else 0.50
    )
    reversao = streak >= 3
    if direcao_atual is None:
        sug = "NEUTRO"
    elif reversao and direcao_atual == "mais_de":
        sug = "ATE"
    elif reversao and direcao_atual == "ate":
        sug = "MAIS_DE"
    else:
        sug = "MAIS_DE" if direcao_atual == "mais_de" else "ATE"

    return {
        "streak": streak,
        "direcao": direcao_atual,
        "prob_reversao": prob_rev,
        "reversao_esperada": reversao,
        "sinal_sugerido": sug,
    }


def _zscore_dict(valores: list[float], ultimo: float) -> dict[str, Any]:
    if len(valores) < 5:
        return {"zscore": 0.0, "outlier": False, "sinal": "NEUTRO"}
    media = float(np.mean(valores))
    desvio = float(np.std(valores))
    if desvio < 1e-12:
        return {"zscore": 0.0, "outlier": False, "sinal": "NEUTRO"}
    z = (ultimo - media) / desvio
    out = abs(z) > 2.0
    if z > 2.0:
        sig = "ATE"
    elif z < -2.0:
        sig = "MAIS_DE"
    else:
        sig = "NEUTRO"
    return {
        "zscore": round(z, 4),
        "media": round(media, 2),
        "desvio": round(desvio, 2),
        "outlier": out,
        "sinal": sig,
    }


def _bollinger_dict(valores: list[float], periodo: int = 20, num_desvios: float = 2.0) -> dict[str, Any]:
    if not valores:
        return {"posicao": 0.5, "sinal": "NEUTRO"}
    vals = valores[-periodo:] if len(valores) >= periodo else valores
    media = float(np.mean(vals))
    desvio = float(np.std(vals))
    sup = media + num_desvios * desvio
    inf = media - num_desvios * desvio
    ultimo = float(valores[-1])
    if abs(sup - inf) < 1e-12:
        pos = 0.5
    else:
        pos = (ultimo - inf) / (sup - inf)
    if pos > 0.9:
        sig = "ATE"
    elif pos < 0.1:
        sig = "MAIS_DE"
    else:
        sig = "NEUTRO"
    return {"banda_superior": round(sup, 2), "banda_inferior": round(inf, 2), "posicao": round(pos, 3), "sinal": sig}


def _momentum_dict(valores: list[float]) -> dict[str, Any]:
    if len(valores) < 5:
        return {"sinal": "NEUTRO", "momentum_3": 0.0}
    m1 = valores[-1] - valores[-2]
    m3 = valores[-1] - valores[-4] if len(valores) >= 4 else 0.0
    acel = 0.0
    if len(valores) >= 3:
        acel = m1 - (valores[-2] - valores[-3])
    if m3 > 5 and acel < -2:
        sig = "ATE"
    elif m3 < -5 and acel > 2:
        sig = "MAIS_DE"
    else:
        sig = "NEUTRO"
    return {"momentum_1": round(m1, 2), "momentum_3": round(m3, 2), "aceleracao": round(acel, 2), "sinal": sig}


def _correlacao_duracao(rows_old_first: list[dict[str, Any]], limiar: float) -> dict[str, Any]:
    """limiar: média (mais_de+ate)/2 ou mais_de_lim para comparar valor_final."""
    if len(rows_old_first) < 10:
        return {"sinal": "NEUTRO", "prob_mais_proximo": 0.5}
    rapido: list[str] = []
    lento: list[str] = []
    for i in range(len(rows_old_first) - 1):
        ev = rows_old_first[i]
        prox = rows_old_first[i + 1]
        d = _duracao_segundos(ev)
        if d is None:
            continue
        vf = _valor_numerico_rodada_row(prox)
        if vf is None:
            continue
        side = "MAIS_DE" if vf > limiar else "ATE"
        if d < 180:
            rapido.append(side)
        else:
            lento.append(side)
    pm_r = sum(1 for x in rapido if x == "MAIS_DE") / len(rapido) if rapido else 0.5
    pm_l = sum(1 for x in lento if x == "MAIS_DE") / len(lento) if lento else 0.5
    ult = rows_old_first[-1]
    du = _duracao_segundos(ult)
    if du is None:
        prob = 0.5
    else:
        prob = pm_r if du < 180 else pm_l
    if prob > 0.55:
        sig = "MAIS_DE"
    elif prob < 0.45:
        sig = "ATE"
    else:
        sig = "NEUTRO"
    return {
        "prob_mais_apos_rapido": round(pm_r, 3),
        "prob_mais_apos_lento": round(pm_l, 3),
        "prob_mais_proximo": round(prob, 3),
        "sinal": sig,
    }


def _taxas_normalizadas(rows_old_first: list[dict[str, Any]]) -> list[float]:
    out: list[float] = []
    for ev in rows_old_first:
        vf = _valor_numerico_rodada_row(ev)
        d = _duracao_segundos(ev)
        if vf is None or d is None or d <= 0:
            continue
        out.append((float(vf) / d) * 60.0)
    return out


def _sinal_para_score(sinal: str) -> float:
    s = (sinal or "").upper()
    if s in ("MAIS_DE", "MAIS DE"):
        return 1.0
    if s == "ATE":
        return -1.0
    return 0.0


def _pesos_efetivos() -> dict[str, float]:
    w: dict[str, float] = {}
    for k, v in _DEFAULT_WEIGHTS.items():
        envk = f"RUA_IND_PESO_{k.upper()}"
        w[k] = _env_float(envk, v)
    s = sum(max(0.0, x) for x in w.values())
    if s <= 0:
        return dict(_DEFAULT_WEIGHTS)
    return {k: max(0.0, v) / s for k, v in w.items()}


def _sinal_medias(valores: list[float]) -> dict[str, Any]:
    if len(valores) < 2:
        return {"tendencia": "NEUTRO", "forca": 0.0}
    sma5 = _calc_sma(valores, 5)
    sma10 = _calc_sma(valores, 10)
    sma20 = _calc_sma(valores, min(20, len(valores)))
    ema10 = _calc_ema(valores, min(10, len(valores)))
    score = 0.0
    if sma5 > sma20:
        score += 1.0
    if sma5 > sma10:
        score += 0.5
    if ema10 > sma20:
        score += 0.5
    tend = "MAIS_DE" if score >= 1.5 else "ATE"
    return {"sma_5": round(sma5, 2), "sma_20": round(sma20, 2), "tendencia": tend, "forca": min(1.0, score / 2.0)}


def _sinal_taxa_norm(taxas: list[float]) -> dict[str, Any]:
    if len(taxas) < 3:
        return {"sinal": "NEUTRO"}
    med = float(np.median(taxas))
    ult = float(taxas[-1])
    if ult > med * 1.08:
        return {"sinal": "MAIS_DE", "ultima_taxa_pm": round(ult, 3), "mediana": round(med, 3)}
    if ult < med * 0.92:
        return {"sinal": "ATE", "ultima_taxa_pm": round(ult, 3), "mediana": round(med, 3)}
    return {"sinal": "NEUTRO", "ultima_taxa_pm": round(ult, 3), "mediana": round(med, 3)}


def _protecao_aplicar(
    ind: dict[str, Any],
    score_base: float,
    forca: float,
) -> tuple[float, Optional[str]]:
    """Retorna (score_ajustado [-1,1], regra ou None)."""
    st = ind.get("streak") or {}
    zs = ind.get("zscore") or {}
    rsi_o = ind.get("rsi") or {}
    try:
        rsi_v = float(rsi_o.get("rsi") or 50)
    except (TypeError, ValueError):
        rsi_v = 50.0
    try:
        zv = float(zs.get("zscore") or 0)
    except (TypeError, ValueError):
        zv = 0.0

    if int(st.get("streak") or 0) >= 5:
        dire = st.get("direcao")
        if dire == "mais_de":
            return -0.95, "STREAK_EXTREMO"
        if dire == "ate":
            return 0.95, "STREAK_EXTREMO"
    if abs(zv) > 2.5:
        sig = str(zs.get("sinal") or "NEUTRO")
        return max(-1.0, min(1.0, _sinal_para_score(sig) * 0.92)), "ZSCORE_EXTREMO"
    if rsi_v > 80:
        return -0.88, "RSI_SOBRECOMPRADO"
    if rsi_v < 20:
        return 0.88, "RSI_SOBREVENDIDO"
    return max(-1.0, min(1.0, score_base)), None


def calcular_ajuste_indicadores_rua(
    rows_desc: list[dict[str, Any]],
    mais_de_lim: int,
    ate_lim: int,
) -> dict[str, Any]:
    """
    Calcula delta_pm ∈ [-forca, forca] e metadados para `fatores_temporais`.

    `rows_desc`: ordem do mais recente ao mais antigo (como `listar_palpita_resultados`).
    """
    forca = _env_float("RUA_INDICADORES_FORCA", 0.12)
    forca = max(0.0, min(0.35, forca))

    out: dict[str, Any] = {
        "ativo": False,
        "delta_pm": 0.0,
        "forca_config": forca,
        "indicadores": {},
        "regra_protecao": None,
        "score_bruto": 0.0,
    }

    if not _env_truthy("RUA_INDICADORES_ATIVOS", "1"):
        return out

    if not rows_desc:
        out["ativo"] = True
        return out

    rows_old = list(reversed(rows_desc))
    valores: list[float] = []
    for r in rows_old:
        v = _valor_numerico_rodada_row(r)
        if v is not None:
            valores.append(v)

    if len(valores) < 5:
        out["ativo"] = True
        out["indicadores"] = {"nota": "amostras_insuficientes", "n": len(valores)}
        return out

    limiar = float(mais_de_lim + ate_lim) / 2.0 if (mais_de_lim + ate_lim) > 0 else float(mais_de_lim or ate_lim or 82)

    taxas = _taxas_normalizadas(rows_old)
    ind_streak = _streak_desde_novo(rows_desc)
    ind_z = _zscore_dict(valores[:-1], valores[-1])
    ind_rsi = _sinal_rsi_dict(valores)
    ind_mm = _sinal_medias(valores)
    ind_bo = _bollinger_dict(valores)
    ind_mo = _momentum_dict(valores)
    ind_du = _correlacao_duracao(rows_old, limiar)
    ind_tx = _sinal_taxa_norm(taxas) if taxas else {"sinal": "NEUTRO"}

    ind_pack = {
        "streak": ind_streak,
        "zscore": ind_z,
        "rsi": ind_rsi,
        "medias_moveis": ind_mm,
        "bollinger": ind_bo,
        "momentum": ind_mo,
        "duracao": ind_du,
        "taxa_norm": ind_tx,
    }
    out["indicadores"] = ind_pack

    w = _pesos_efetivos()
    score = 0.0
    score += _sinal_para_score(str(ind_streak.get("sinal_sugerido", "NEUTRO"))) * w["streak"]
    score += _sinal_para_score(str(ind_z.get("sinal", "NEUTRO"))) * w["zscore"]
    score += _sinal_para_score(str(ind_rsi.get("sinal", "NEUTRO"))) * w["rsi"]
    score += _sinal_para_score(str(ind_mm.get("tendencia", "NEUTRO"))) * w["medias"]
    score += _sinal_para_score(str(ind_bo.get("sinal", "NEUTRO"))) * w["bollinger"]
    score += _sinal_para_score(str(ind_mo.get("sinal", "NEUTRO"))) * w["momentum"]
    score += _sinal_para_score(str(ind_du.get("sinal", "NEUTRO"))) * w["duracao"]
    score += _sinal_para_score(str(ind_tx.get("sinal", "NEUTRO"))) * w["taxa_norm"]

    score_clamped = max(-1.0, min(1.0, score))
    score_prot, regra = _protecao_aplicar(ind_pack, score_clamped, forca)
    delta = max(-forca, min(forca, score_prot * forca))

    out["ativo"] = True
    out["delta_pm"] = round(delta, 5)
    out["score_bruto"] = round(score_prot, 4)
    out["regra_protecao"] = regra
    return out


def resumo_indicadores_para_ia(meta: dict[str, Any]) -> str:
    """Texto curto para o prompt da IA local."""
    if not meta.get("ativo"):
        return ""
    ind = meta.get("indicadores") or {}
    if ind.get("nota") == "amostras_insuficientes":
        return "[Indicadores] Poucas rodadas com contagem — indicadores técnicos fracos.\n"
    lines = [
        "[Indicadores técnicos sobre contagem final e duração das rodadas]",
        f"ΔP(Mais) sugerido (antes do FR): {meta.get('delta_pm', 0)} | regra: {meta.get('regra_protecao') or 'combinado'}",
    ]
    st = ind.get("streak") or {}
    if st:
        lines.append(
            f"Streak: {st.get('streak')}× {st.get('direcao')} → sugestão {st.get('sinal_sugerido')}"
        )
    rsi = ind.get("rsi") or {}
    if rsi:
        lines.append(f"RSI(14)≈{rsi.get('rsi')} → {rsi.get('sinal')}")
    z = ind.get("zscore") or {}
    if z:
        lines.append(f"Z-score última contagem: {z.get('zscore')} → {z.get('sinal')}")
    return "\n".join(lines) + "\n"
