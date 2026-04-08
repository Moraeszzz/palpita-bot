"""
Agrega «estratégias» a partir dos payloads gravados nas análises (ambiente real),
para comparar taxas de acerto e escolher preferências (ex.: fonte ia_openrouter na Rua).
"""

from __future__ import annotations

import json
from typing import Any, Optional


def _as_dict(payload: Any) -> Optional[dict[str, Any]]:
    if payload is None:
        return None
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        s = payload.strip()
        if not s or s == "{}":
            return None
        try:
            o = json.loads(s)
            return o if isinstance(o, dict) else None
        except Exception:
            return None
    return None


def extrair_chave_estrategia(tipo_evento: str, payload: Any) -> str:
    """
    Identificador estável para agrupar resultados (mesmo mercado = mesma chave se payload igual).
    """
    tipo_evento = (tipo_evento or "").strip().lower()
    p = _as_dict(payload)
    if not p:
        return "sem_payload"

    if tipo_evento == "rua":
        fonte = str(p.get("fonte") or "sem_fonte").strip() or "sem_fonte"
        ens = p.get("ensemble_rua")
        modo = ""
        if isinstance(ens, dict):
            modo = str(ens.get("modo") or ens.get("MODO") or "").strip()
        if modo:
            return f"{fonte}|ens_{modo}"
        return fonte

    if tipo_evento == "rodovia":
        ft = p.get("fatores_temporais") if isinstance(p.get("fatores_temporais"), dict) else {}
        reg = str(ft.get("regime_horario") or "sem_regime").strip() or "sem_regime"
        ra = ft.get("regime_aprendizado")
        ap = "nao"
        fonte_ra = ""
        if isinstance(ra, dict):
            if ra.get("ativo") is True:
                ap = "sim"
            fonte_ra = str(ra.get("fonte") or "").strip()
        extra = f"|{fonte_ra}" if fonte_ra else ""
        return f"regime_{reg}|aprendido_{ap}{extra}"

    if tipo_evento == "bitcoin":
        ps = p.get("probabilidade_sobe")
        try:
            pm = float(ps) if ps is not None else 0.5
        except (TypeError, ValueError):
            pm = 0.5
        margin = abs(pm - 0.5)
        if margin >= 0.12:
            return "conviccao_alta"
        if margin >= 0.06:
            return "conviccao_media"
        return "conviccao_baixa"

    return "outro"


def melhor_estrategia(
    contagens: dict[str, dict[str, int]],
    min_amostras: int = 5,
) -> tuple[Optional[str], float, int]:
    """
    Escolhe a chave com maior taxa de acerto entre as que têm pelo menos `min_amostras` jogos.
    Empate: prefere mais amostras.
    """
    best_k: Optional[str] = None
    best_taxa = -1.0
    best_n = 0
    for k, v in contagens.items():
        certos = int(v.get("certos") or 0)
        erros = int(v.get("erros") or 0)
        n = certos + erros
        if n < min_amostras:
            continue
        taxa = certos / n if n else 0.0
        if taxa > best_taxa or (abs(taxa - best_taxa) < 1e-9 and n > best_n):
            best_taxa = taxa
            best_n = n
            best_k = k
    return best_k, best_taxa, best_n


def taxa_por_chave(contagens: dict[str, dict[str, int]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for chave, v in sorted(contagens.items(), key=lambda x: (-(x[1].get("certos", 0) + x[1].get("erros", 0)), x[0])):
        certos = int(v.get("certos") or 0)
        erros = int(v.get("erros") or 0)
        n = certos + erros
        rows.append(
            {
                "chave": chave,
                "certos": certos,
                "erros": erros,
                "total": n,
                "taxa_pct": round((certos / n * 100.0) if n else 0.0, 2),
            }
        )
    return rows
