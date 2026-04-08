"""
Parâmetros do modelo local Rua para laboratório offline e produção.

O filtro opcional por FR (`fluxo_relativo` em `fatores_temporais`) aplica-se
depois de P(Mais) base (Laplace + racha + Δ indicadores). Indicadores: ver
`rua_technical_indicators` e `delta_pm_indicadores` em `fatores_temporais`.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Optional


def _env_get(overrides: Optional[dict[str, Any]], key: str, default: str) -> str:
    if overrides and key in overrides and overrides[key] is not None:
        return str(overrides[key]).strip()
    return str(os.environ.get(key, default)).strip()


@dataclass(frozen=True)
class RuaLabWeights:
    fr_extremo_alto: float
    fr_extremo_baixo: float
    fr_meio_termo_encolher: float


def parse_rua_lab_weights(overrides: Optional[dict[str, Any]] = None) -> RuaLabWeights:
    """Lê ENV (e opcionalmente `overrides` com chaves RUA_*)."""
    g = lambda k, d: _env_get(overrides, k, d)
    fea = float(g("RUA_FR_EXTREMO_ALTO", "1.12").replace(",", "."))
    feb = float(g("RUA_FR_EXTREMO_BAIXO", "0.88").replace(",", "."))
    fme = max(0.0, min(1.0, float(g("RUA_FR_MEIO_TERMO_ENCOLHER", "0.50").replace(",", "."))))
    return RuaLabWeights(
        fr_extremo_alto=fea,
        fr_extremo_baixo=feb,
        fr_meio_termo_encolher=fme,
    )


def _clamp_pm_ensemble(pm: float) -> float:
    return max(0.05, min(0.95, float(pm)))


def fr_em_extremo_w(fr: float, w: RuaLabWeights) -> bool:
    return fr >= w.fr_extremo_alto or fr <= w.fr_extremo_baixo


def encolher_prob_mais_de_meio_termo_fr_w(
    prob_mais_de: float,
    fatores: dict[str, Any],
    w: RuaLabWeights,
) -> tuple[float, float]:
    if w.fr_meio_termo_encolher >= 0.999:
        pm = max(0.05, min(0.95, float(prob_mais_de)))
        return pm, max(0.05, min(0.95, 1.0 - pm))
    fr = fatores.get("fluxo_relativo")
    if fr is None:
        pm = max(0.05, min(0.95, float(prob_mais_de)))
        return pm, max(0.05, min(0.95, 1.0 - pm))
    try:
        frf = float(fr)
    except (TypeError, ValueError):
        pm = max(0.05, min(0.95, float(prob_mais_de)))
        return pm, max(0.05, min(0.95, 1.0 - pm))
    if fr_em_extremo_w(frf, w):
        pm = max(0.05, min(0.95, float(prob_mais_de)))
        return pm, max(0.05, min(0.95, 1.0 - pm))
    k = w.fr_meio_termo_encolher
    pm = max(0.05, min(0.95, float(prob_mais_de)))
    pm2 = 0.5 + (pm - 0.5) * k
    pm2 = max(0.05, min(0.95, pm2))
    pa2 = 1.0 - pm2
    return pm2, pa2


def ajuste_prob_por_fatores_parametrizado(
    pm: float,
    fatores: dict[str, Any],
    w: RuaLabWeights,
) -> float:
    """Aplica só o clamp e o encolher por FR (sem ensemble nem sub-modelos)."""
    pm0 = _clamp_pm_ensemble(float(pm))
    pm2, _ = encolher_prob_mais_de_meio_termo_fr_w(pm0, fatores, w)
    fatores["_ensemble_rua_meta"] = {
        "modo": "direto",
        "p_ensemble": round(pm2, 4),
        "p_final_apos_filtro_fr": round(pm2, 4),
    }
    return pm2


def recomputar_probabilidade_rua_lab(
    payload: dict[str, Any],
    overrides: dict[str, Any],
) -> Optional[float]:
    """
    Recomputa P(Mais) canónica (antes de RUA_INVERT na saída) a partir de
    `pm_laplace_pre_ensemble` + `fatores_temporais` gravados.
    """
    pm_lap = payload.get("pm_laplace_pre_ensemble")
    if pm_lap is None:
        fb = payload.get("fallback_estatistico")
        if isinstance(fb, dict):
            pm_lap = fb.get("pm_laplace_pre_ensemble")
            if pm_lap is None:
                pm_lap = fb.get("probabilidade_mais_de")
    if pm_lap is None:
        pm_lap = payload.get("probabilidade_mais_de")
        ft0 = payload.get("fatores_temporais")
        if isinstance(ft0, dict) and ft0.get("inversao_rua_ativa"):
            try:
                pm_lap = 1.0 - float(pm_lap)
            except (TypeError, ValueError):
                pm_lap = None
    if pm_lap is None:
        return None
    ft = payload.get("fatores_temporais")
    if not isinstance(ft, dict):
        return None
    try:
        pm0 = float(pm_lap)
    except (TypeError, ValueError):
        return None
    try:
        d_ind = float(ft.get("delta_pm_indicadores") or 0.0)
    except (TypeError, ValueError):
        d_ind = 0.0
    pm0 = max(0.0, min(1.0, pm0 + d_ind))
    w = parse_rua_lab_weights(overrides)
    ft2 = copy.deepcopy(ft)
    return ajuste_prob_por_fatores_parametrizado(pm0, ft2, w)
