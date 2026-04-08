from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from typing import Any, Optional

import aiohttp

import database as db
from api_client import REQUEST_TIMEOUT
from hub_dropout import avaliar_dropout_hub, encolher_probabilidade_dropout
from palpita_public import get_market, list_open_markets_all_pages, pick_latest_market_id_per_tipo
from palpita_resultados_watcher import _classificar_mais_ate

logger = logging.getLogger(__name__)


def _env_float_first(default: str, *keys: str) -> float:
    for k in keys:
        raw = os.environ.get(k)
        if raw is not None and str(raw).strip() != "":
            return float(str(raw).strip().replace(",", "."))
    return float(str(default).replace(",", "."))


_RODOVIA_MARGE_LIMIAR_EXTREMO = max(
    0.0,
    min(
        0.12,
        _env_float_first(
            "0.03",
            "RODOVIA_MARGE_LIMIAR_EXTREMO",
            "RODOVIA_MARGE",
            "ROUTE_MARGE",
        ),
    ),
)
_RODOVIA_CONFIANCA_MEDIA_MIN = max(
    0.02,
    min(
        0.25,
        _env_float_first("0.08", "MARGE_CONFIDENCE", "RODOVIA_CONFIANCA_MEDIA_MIN"),
    ),
)
_acm = max(
    0.05,
    min(0.45, float(os.environ.get("RODOVIA_CONFIANCA_ALTA_MIN", "0.14"))),
)
_RODOVIA_CONFIANCA_ALTA_MIN = max(_RODOVIA_CONFIANCA_MEDIA_MIN + 0.02, _acm)

CACHE_TTL_SEC = 90.0
_RODOVIA_INV_RAW = (
    (os.environ.get("RODOVIA_INVERTER_PARAMETROS") or os.environ.get("INVERT_RODOVIA") or "0").strip()
)
RODOVIA_INVERTER_PARAMETROS = _RODOVIA_INV_RAW.lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_cache_payload: Optional[dict[str, Any]] = None
_cache_market_id: Optional[int] = None
_cache_ts: float = 0.0


def _is_generic_rodovia_label(txt: Optional[str]) -> bool:
    s = str(txt or "").strip().lower()
    if not s:
        return True
    if "rodovia (5 minutos): quantos carros" in s:
        return True
    return s == "rodovia"


def _normalizar_chave_rodovia(txt: Optional[str]) -> str:
    s = str(txt or "").strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\s+", " ", s)
    return s


def _inteiro_primeiro_numero(txt: Optional[str]) -> Optional[int]:
    if not txt:
        return None
    m = re.search(r"(\d+)", str(txt))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _rodovia_local_from_text(
    description: Optional[str],
    title: Optional[str],
    slug: Optional[str],
) -> str:
    d = str(description or "").strip()
    if d:
        for ln in d.splitlines():
            t = ln.strip()
            if t and not _is_generic_rodovia_label(t):
                return t
    t = str(title or "").strip()
    if t and not _is_generic_rodovia_label(t):
        parts = [p.strip() for p in re.split(r"\s+[—-]\s+", t) if p.strip()]
        if len(parts) >= 2:
            return " — ".join(parts[:2])
        return t
    s = str(slug or "").strip()
    if s:
        slug_txt = s.replace("-", " ").strip()
        if not _is_generic_rodovia_label(slug_txt):
            return slug_txt
    return "Rodovia (não identificada)"


def _lado_resultado_row(row: dict[str, Any]) -> Optional[str]:
    rs = row.get("resultado_selection_id")
    if rs is None:
        return None
    try:
        rs_i = int(rs)
    except (TypeError, ValueError):
        return None
    md_id = row.get("opcao_mais_de_id")
    at_id = row.get("opcao_ate_id")
    try:
        if md_id is not None and int(md_id) == rs_i:
            return "mais_de"
    except (TypeError, ValueError):
        pass
    try:
        if at_id is not None and int(at_id) == rs_i:
            return "ate"
    except (TypeError, ValueError):
        pass
    lbl = str(row.get("resultado_label") or "").lower()
    if "mais de" in lbl:
        return "mais_de"
    if "até" in lbl or "ate" in lbl:
        return "ate"
    return None


def _to_pct(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _resumo_curto(
    pm: float,
    pa: float,
    rodovia_local: str,
    n_local: int,
) -> str:
    lado = "Mais de" if pm >= pa else "Até"
    confiança = abs(pm - pa)
    conf_txt = (
        "alta"
        if confiança >= _RODOVIA_CONFIANCA_ALTA_MIN
        else ("média" if confiança >= _RODOVIA_CONFIANCA_MEDIA_MIN else "baixa")
    )
    return (
        f"Sinal para {lado}. Base: taxa «Mais de» no histórico desta rodovia (n={n_local}). "
        f"Confiança {conf_txt}. Modelo sem sub-regimes horários nem padrão «mesma hora»."
    )


async def obter_limies_mercado_rodovia_aberto(
    rodovia_local_preferida: Optional[str] = None,
) -> tuple[
    Optional[int], Optional[int], Optional[int], Optional[str], Optional[int], Optional[int], Optional[str]
]:
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            items = await list_open_markets_all_pages(session)
            ids = pick_latest_market_id_per_tipo(items)
            mid = ids.get("rodovia")
            if not mid:
                return None, None, None, None, None, None, None
            m = await get_market(session, int(mid))
            if not m:
                return None, None, None, None, None, None, None
            local = _rodovia_local_from_text(m.get("description"), m.get("title"), m.get("slug"))
            if rodovia_local_preferida and local.strip().lower() != str(rodovia_local_preferida).strip().lower():
                return None, None, None, None, None, None, None
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
            ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
            n_mais = _inteiro_primeiro_numero(ml)
            n_ate = _inteiro_primeiro_numero(al)
            slug = (m.get("slug") or "") or ""
            return n_mais, n_ate, int(mid), slug, mid_mais, mid_ate, local
    except Exception:
        logger.exception("obter_limies_mercado_rodovia_aberto")
        return None, None, None, None, None, None, None


def obter_cache_probabilidade_rodovia(market_id: int) -> Optional[dict[str, Any]]:
    global _cache_payload, _cache_market_id, _cache_ts
    if _cache_payload is None or _cache_market_id != market_id:
        return None
    if (time.time() - _cache_ts) >= CACHE_TTL_SEC:
        return None
    return dict(_cache_payload)


def definir_cache_probabilidade_rodovia(payload: dict[str, Any], market_id: int) -> None:
    global _cache_payload, _cache_market_id, _cache_ts
    _cache_payload = dict(payload)
    _cache_market_id = market_id
    _cache_ts = time.time()


def limpar_cache_probabilidade_rodovia() -> None:
    global _cache_payload, _cache_market_id, _cache_ts
    _cache_payload = None
    _cache_market_id = None
    _cache_ts = 0.0


async def disparar_analise_automatica_rodovia(market_id: int, limite_historico: int = 180) -> None:
    mid = int(market_id)
    if await db.obter_payload_analise_rodovia_json(mid):
        return
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            m = await get_market(session, mid)
            if not m:
                return
            local = _rodovia_local_from_text(m.get("description"), m.get("title"), m.get("slug"))
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
        ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
        n_mais = _inteiro_primeiro_numero(ml)
        n_ate = _inteiro_primeiro_numero(al)
        if n_mais is None or n_ate is None:
            return
        await analisar_probabilidade_rodovia(
            mais_de_lim=int(n_mais),
            ate_lim=int(n_ate),
            rodovia_local=local,
            limite_historico=limite_historico,
            market_id_cache=mid,
            opcao_mais_de_id=mid_mais,
            opcao_ate_id=mid_ate,
        )
    except Exception:
        logger.exception("disparar_analise_automatica_rodovia mid=%s", market_id)


async def analisar_probabilidade_rodovia(
    *,
    mais_de_lim: int,
    ate_lim: int,
    rodovia_local: str,
    limite_historico: int = 180,
    market_id_cache: Optional[int] = None,
    opcao_mais_de_id: Optional[int] = None,
    opcao_ate_id: Optional[int] = None,
) -> dict[str, Any]:
    if market_id_cache is not None:
        frozen = await db.obter_payload_analise_rodovia_json(int(market_id_cache))
        if frozen is not None:
            return dict(frozen)

    lim = max(20, min(int(limite_historico), 500))
    rows = await db.listar_palpita_resultados(tipo_evento="rodovia", limite=lim)
    local_norm = _normalizar_chave_rodovia(rodovia_local)
    rows_local = [
        r
        for r in rows
        if _normalizar_chave_rodovia(
            r.get("rodovia_local")
            or r.get("rodovia_analise_local")
            or _rodovia_local_from_text(r.get("rodovia_local"), r.get("titulo_mercado"), r.get("slug"))
        )
        == local_norm
    ]

    local_lados = [x for x in (_lado_resultado_row(r) for r in rows_local) if x]

    local_taxa_mais = (
        (sum(1 for x in local_lados if x == "mais_de") / len(local_lados)) if local_lados else 0.5
    )

    base_pm = float(local_taxa_mais)

    limiar = (int(mais_de_lim) + int(ate_lim)) / 2.0
    _adj_lim = _RODOVIA_MARGE_LIMIAR_EXTREMO
    if limiar >= 120:
        base_pm -= _adj_lim
    elif limiar <= 70:
        base_pm += _adj_lim

    hub_rows = await db.listar_ultimos_acertos_analise_rodovia_detalhe(None, 50)
    drop_hub = avaliar_dropout_hub(hub_rows)
    base_pm = encolher_probabilidade_dropout(base_pm, drop_hub)

    pm_modelo = _to_pct(base_pm)
    pa_modelo = _to_pct(1.0 - pm_modelo)

    if RODOVIA_INVERTER_PARAMETROS:
        pm = pa_modelo
        pa = pm_modelo
    else:
        pm = pm_modelo
        pa = pa_modelo

    ent_lado = "mais_de" if pm >= pa else "ate"
    ent_pct = round((pm if ent_lado == "mais_de" else pa) * 100.0, 1)
    ent_rot = f"Mais de {mais_de_lim}" if ent_lado == "mais_de" else f"Até {ate_lim}"

    out = {
        "fonte": "rodovia_historico_local",
        "probabilidade_mais_de": round(pm, 4),
        "probabilidade_ate": round(pa, 4),
        "proximo_mercado": {"mais_de": int(mais_de_lim), "ate": int(ate_lim)},
        "rodovia_local": rodovia_local,
        "n_linhas_historico": len(rows),
        "n_linhas_historico_local": len(rows_local),
        "fatores_temporais": {
            "taxa_local_mais_de": round(local_taxa_mais, 4),
            "inversao_parametros_ativa": bool(RODOVIA_INVERTER_PARAMETROS),
            "dropout_erro_hub": drop_hub,
        },
        "entrada": {"lado": ent_lado, "rotulo": ent_rot, "percentual": ent_pct},
        "resumo_pt": _resumo_curto(
            pm,
            pa,
            rodovia_local,
            len(local_lados),
        ),
    }
    if market_id_cache is not None and opcao_mais_de_id is not None and opcao_ate_id is not None:
        await db.tentar_persistir_analise_rodovia_inicial(
            int(market_id_cache),
            rodovia_local,
            out,
            int(opcao_mais_de_id),
            int(opcao_ate_id),
        )
        definir_cache_probabilidade_rodovia(out, int(market_id_cache))
    return out
