"""
Extração de contagens a partir de GET /markets/{{id}} (API pública Palpita).

Usado pelo watcher (gravar RESOLVED), pelo snapshot do hub (mercado OPEN ao vivo)
e por rotinas de scraping quando a API não traz o número mostrado na web.
"""

from __future__ import annotations

import re
from typing import Any, Optional


def int_ok(v: Any) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _mercado_stream_contagem_live(market: dict[str, Any]) -> bool:
    """Rua/carros ao vivo — metadata usa valueFinal e por vezes só valueNeeded no SSR."""
    lt = str(market.get("liveType") or "").lower()
    tg = str(market.get("target") or "").lower()
    if "carscountstreaming" in lt or "live.people.count" in tg:
        return True
    # Novos valores em liveType/target ou mercados Rua sem os campos antigos na API
    if "streaming" in lt and "count" in lt:
        return True
    if "people" in tg and "count" in tg:
        return True
    from palpita_api import tipo_evento_rua

    if tipo_evento_rua(str(market.get("title") or ""), str(market.get("slug") or "")):
        return True
    meta = market.get("metadata") if isinstance(market.get("metadata"), dict) else {}
    su = str(meta.get("streamUrl") or meta.get("stream_url") or "").lower()
    if "oracore" in su or "streaming3" in su:
        return True
    return False


def _ignorar_zero_placeholder(market: dict[str, Any]) -> bool:
    """
    Não tratar 0 como contagem real enquanto o JSON/HTML ainda não hidratou
    (valueFinal/countHistory a 0 no início do OPEN).
    """
    if _mercado_aberto_stream(market):
        return True
    if str(market.get("status", "")).upper() != "OPEN":
        return False
    from palpita_api import tipo_evento_rua

    if tipo_evento_rua(str(market.get("title") or ""), str(market.get("slug") or "")):
        return True
    meta = market.get("metadata") if isinstance(market.get("metadata"), dict) else {}
    su = str(meta.get("streamUrl") or meta.get("stream_url") or "").lower()
    return "oracore" in su or "streaming3" in su


def _mercado_aberto_stream(market: dict[str, Any]) -> bool:
    return str(market.get("status", "")).upper() == "OPEN" and _mercado_stream_contagem_live(market)


def ultimo_count_em_historicos(obj: Optional[dict[str, Any]]) -> Optional[int]:
    """Último registo de listas tipo countHistory (valor no instante mais recente da série)."""
    if not isinstance(obj, dict):
        return None
    for key in (
        "countHistory",
        "detectionHistory",
        "countSnapshots",
        "metricHistory",
        "metricsHistory",
        "resolutionHistory",
        "timeline",
        "countTimeline",
        "history",
    ):
        h = obj.get(key)
        if not isinstance(h, list) or not h:
            continue
        last = h[-1]
        if isinstance(last, dict):
            for fk in (
                "count",
                "total",
                "value",
                "detectedCount",
                "finalCount",
                "amount",
                "quantity",
            ):
                n = int_ok(last.get(fk))
                if n is not None:
                    return n
        else:
            n = int_ok(last)
            if n is not None:
                return n
    return None


def extrair_contagem_campos_escalares(market: dict[str, Any]) -> Optional[int]:
    """Percorre chaves do mercado; entradas mais tardias na lista sobrescrevem."""
    best: Optional[int] = None
    for key in (
        "vehicleCount",
        "carCount",
        "passagens",
        "contagem",
        "detectedCount",
        "outcomeCount",
        "resolutionCount",
        "finalCount",
        "currentCount",
        "liveCount",
        "totalCount",
    ):
        n = int_ok(market.get(key))
        if n is not None:
            best = n
    nested = market.get("resolution")
    if isinstance(nested, dict):
        for key in ("count", "value", "detectedCount", "outcomeCount", "finalCount"):
            n = int_ok(nested.get(key))
            if n is not None:
                best = n
    meta = market.get("metadata")
    if isinstance(meta, dict):
        n = int_ok(meta.get("valueFinal"))
        if n is not None and not (n == 0 and _ignorar_zero_placeholder(market)):
            best = n
        # valueNeeded = limiar do mercado, não contagem ao vivo.
    note = market.get("resolutionNote") or market.get("outcomeDescription")
    if isinstance(note, str):
        m = re.search(r"(\d{1,4})\s*(?:passagens|ve[ií]culos|carros|contagem)", note, re.I)
        if m:
            try:
                best = int(m.group(1))
            except ValueError:
                pass
    return best


def contagem_oficial_prioritaria(market: dict[str, Any]) -> Optional[int]:
    """Campos que a API costuma preencher sobretudo após RESOLVED."""
    nested = market.get("resolution")
    if isinstance(nested, dict):
        for key in (
            "finalCount",
            "outcomeCount",
            "resolvedCount",
            "officialCount",
            "count",
            "value",
            "detectedCount",
        ):
            n = int_ok(nested.get(key))
            if n is not None:
                return n
    for key in ("finalCount", "resolutionCount", "outcomeCount"):
        n = int_ok(market.get(key))
        if n is not None:
            return n
    return None


def resolver_contagem_gravacao(market: dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    """
    Devolve (contagem_final, quantidade_passagens).

    - quantidade_passagens: último instante conhecido (séries) ou fallback escalares.
    - contagem_final: resolução oficial quando existir; senão último da série.
    """
    ultimo = ultimo_count_em_historicos(market)
    if ultimo is None:
        nested = market.get("resolution")
        if isinstance(nested, dict):
            ultimo = ultimo_count_em_historicos(nested)

    oficial = contagem_oficial_prioritaria(market)
    if oficial is None:
        oficial = extrair_contagem_campos_escalares(market)

    q_pass = ultimo if ultimo is not None else oficial
    c_final = oficial if oficial is not None else ultimo
    return c_final, q_pass


def _chave_suspeita_contagem(lk: str) -> bool:
    """Evita confundir contagens com preços, probabilidades ou metadados."""
    if any(
        x in lk
        for x in (
            "price",
            "prob",
            "odds",
            "implied",
            "percent",
            "fee",
            "limit",
            "margin",
            "spread",
            "volume",
            "liquidity",
            "stake",
            "payout",
        )
    ):
        return False
    if any(x in lk for x in ("page", "totalpages", "offset", "version", "duration")):
        return False
    return True


def contagem_busca_profunda_api(market: dict[str, Any], max_depth: int = 14) -> Optional[int]:
    """
    Percorre o JSON do mercado (estruturas aninhadas variam) e escolhe um inteiro
    associado a chaves típicas de «contagem ao vivo» (prioridade por nome da chave).
    """
    best: Optional[tuple[int, int]] = None  # (score, valor)

    def score_key(lk: str) -> int:
        if not _chave_suspeita_contagem(lk):
            return 0
        if lk == "valuefinal":
            return 110
        if lk == "valueneeded":
            return 0
        if "current" in lk and "count" in lk:
            return 100
        if lk == "livecount" or ("live" in lk and "count" in lk):
            return 95
        if "detected" in lk:
            return 92
        if "vehicle" in lk and "count" in lk:
            return 90
        if "passag" in lk or "contagem" in lk:
            return 88
        if "metric" in lk and "count" in lk:
            return 80
        if "stream" in lk and "count" in lk:
            return 78
        if "snapshot" in lk and "count" in lk:
            return 76
        if lk.endswith("count") and lk not in ("account",):
            return 45
        if lk == "count":
            return 35
        return 0

    def walk(obj: Any, depth: int) -> None:
        nonlocal best
        if depth > max_depth:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                lk = str(k).lower()
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    n = int_ok(v)
                    if n is None or n < 0 or n > 999999:
                        continue
                    sc = score_key(lk)
                    if sc > 0:
                        if best is None or sc > best[0] or (sc == best[0] and n > best[1]):
                            best = (sc, n)
                elif isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(obj, list):
            for x in obj[:60]:
                walk(x, depth + 1)

    walk(market, 0)
    return best[1] if best else None


def contagem_atual_mercado_aberto(market: Optional[dict[str, Any]]) -> Optional[int]:
    """
    «Contagem atual» do mercado em curso (OPEN): coincide com o último ponto de
    countHistory/detectionHistory quando a API envia série; caso contrário tenta
    currentCount/liveCount, depois busca profunda no JSON, por fim escalares.
    """
    if not isinstance(market, dict):
        return None
    u = ultimo_count_em_historicos(market)
    if u is not None:
        # Série pode ter ponto 0 placeholder antes de hidratar — não fixar em 0 no OPEN.
        if u == 0 and _ignorar_zero_placeholder(market):
            pass
        else:
            return u
    nested = market.get("resolution")
    if isinstance(nested, dict):
        u = ultimo_count_em_historicos(nested)
        if u is not None:
            return u
    meta = market.get("metadata")
    if isinstance(meta, dict):
        n = int_ok(meta.get("valueFinal"))
        if n is not None:
            # valueFinal=0 no JSON antes do SSR completo não é contagem real.
            if n == 0 and _ignorar_zero_placeholder(market):
                pass
            else:
                return n
        for mk in ("liveCount", "currentCount", "detectedCount", "streamCount", "vehicleCount"):
            n = int_ok(meta.get(mk))
            if n is not None:
                if n == 0 and _ignorar_zero_placeholder(market):
                    continue
                return n
        # valueNeeded é o limiar «Mais de N / Até N», não a contagem de passagens.
    for key in ("currentCount", "liveCount", "detectedCount", "count"):
        n = int_ok(market.get(key))
        if n is not None:
            return n
    prof = contagem_busca_profunda_api(market)
    if prof is not None:
        return prof
    return extrair_contagem_campos_escalares(market)
