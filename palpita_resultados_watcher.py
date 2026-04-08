"""
Monitora a API pública Palpita e grava no SQLite cada rodada RESOLVED dos três
eventos principais (Rua, Bitcoin, Rodovia), a partir do momento em que o watcher
passa a acompanhar os market_id atuais.

Ciclo contínuo: quando uma rodada fecha (RESOLVED), gravamos o resultado e **de seguida**
voltamos a listar mercados OPEN para anexar o próximo `market_id` que a Palpita já
publicou (a plataforma cria o mercado; o bot apenas descobre e puxa GET /markets/{{id}}).
Se o novo OPEN ainda não aparecer na listagem, o estado fica vazio até ao próximo tick
ou a uma segunda passagem rápida após gravação.

Contagem: por padrão só da API (countHistory, finalCount, resolution, etc.). Scrape da
página `/live` para **contagem** só com `PALPITA_SNAPSHOT_SCRAPE=1`. **valueFinal** em
falta na API é obtido por scrape dedicado (`PALPITA_VALUEFINAL_*`, backfill), não por
este flag.

Variáveis: PALPITA_RESULTADOS_INTERVAL_SEC (default 4),
           DISABLE_PALPITA_RESULTADOS_WATCHER=1 para desligar.
           Gravação rápida na lista: PALPITA_VALUEFINAL_PRE_INSERT_API_ATTEMPTS (default 2),
           PALPITA_VALUEFINAL_PRE_INSERT_DELAY_SEC (default 0.75), PALPITA_VALUEFINAL_SCRAPE_BEFORE_INSERT=0.
           metadata.valueFinal: PALPITA_VALUEFINAL_API_* (re-GET), PALPITA_VALUEFINAL_SCRAPE_*,
           PALPITA_LIVE_PAGE_BASES (app.palpita.io + app.previsao.io), PALPITA_VALUEFINAL_BACKFILL
           (re-tenta mercados sem valueFinal ou sem contagem alinhada), PALPITA_SNAPSHOT_SCRAPE
           (opcional: scrape de contagem na `/live` no fallback pós-RESOLVED),
           PALPITA_POS_RESOLVE_SCRAPE_DELAY_SEC,
           PALPITA_REPARA_COLETA_LIMITE / PALPITA_REPARA_ACERTOS_LIMITE (reparação de linhas e acertos).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Optional

import aiohttp

import database as db
from api_client import REQUEST_TIMEOUT
from palpita_contagem import int_ok, resolver_contagem_gravacao
from palpita_live_scrape import (
    fetch_contagem_live_pages_for_snapshot,
    fetch_valuefinal_from_live_pages,
    scrape_contagem_from_live_pages_enabled,
)
from palpita_public import (
    get_market,
    list_open_markets_all_pages,
    pick_latest_market_id_per_tipo,
    public_api_base,
    tipo_evento_principal,
)
from utils.market_resolution import label_for_selection, winning_selection_id_from_market

logger = logging.getLogger(__name__)

INTERVAL_SEC = max(3, int(os.environ.get("PALPITA_RESULTADOS_INTERVAL_SEC", "4")))

# valueFinal na API/HTML muitas vezes só fica estável segundos após RESOLVED (como F5 no browser).
_VALUEFINAL_API_ATTEMPTS = max(1, int(os.environ.get("PALPITA_VALUEFINAL_API_ATTEMPTS", "10")))
_VALUEFINAL_API_DELAY_SEC = max(0.5, float(os.environ.get("PALPITA_VALUEFINAL_API_DELAY_SEC", "2.5")))
# Antes de INSERT na BD: poucos GET + pausa curta; valueFinal pesado fica para o backfill (evita lista hub «atrasada» minutos).
_PRE_INSERT_API_ATTEMPTS = max(1, int(os.environ.get("PALPITA_VALUEFINAL_PRE_INSERT_API_ATTEMPTS", "2")))
_PRE_INSERT_DELAY_SEC = max(0.1, float(os.environ.get("PALPITA_VALUEFINAL_PRE_INSERT_DELAY_SEC", "0.75")))
# Scrape de contagem no watcher: pausa antes do GET /live (pós-encerramento).
_POS_RESOLVE_SCRAPE_DELAY_SEC = max(0.0, float(os.environ.get("PALPITA_POS_RESOLVE_SCRAPE_DELAY_SEC", "2.0")))

# Último market_id OPEN visto por tipo (None = ainda não calibrado).
_state_last_open_id: dict[str, Optional[int]] = {"rua": None, "bitcoin": None, "rodovia": None}

TIPOS = ("rua", "bitcoin", "rodovia")

ID_SCAN_MAX = max(5, int(os.environ.get("PALPITA_RESULTADOS_ID_SCAN_MAX", "55")))


async def _descobrir_open_por_ids_consecutivos(
    session: aiohttp.ClientSession,
    tipo: str,
    apos_id: int,
) -> Optional[int]:
    """
    Se a listagem OPEN não trouxe o mercado novo (paginação, cache ou título fora do padrão),
    tenta GET /markets/{id} em ids consecutivos acima do mercado acabado de resolver.
    """
    for delta in range(1, ID_SCAN_MAX + 1):
        mid = apos_id + delta
        m = await get_market(session, mid)
        if not m:
            continue
        if str(m.get("status", "")).upper() != "OPEN":
            continue
        t = tipo_evento_principal(
            str(m.get("title") or ""),
            str(m.get("slug") or ""),
            market_id=mid,
        )
        if t == tipo:
            return mid
    return None


async def _sincronizar_mercado_aberto_apos_resolucao(
    session: aiohttp.ClientSession,
    tipo: str,
    id_mercado_resolvido: int,
) -> None:
    """Define _state_last_open_id após gravar RESOLVED: listagem OPEN e, se falhar, varredura por id."""
    open_ids = await _listar_open_ids_por_tipo(session)
    novo = open_ids.get(tipo)
    if novo is not None and novo > id_mercado_resolvido:
        _state_last_open_id[tipo] = novo
        await _persistir_snapshot_open(session, tipo, novo)
        if tipo == "rua":
            _disparar_analise_rua_background(novo)
        if tipo == "rodovia":
            _disparar_analise_rodovia_background(novo)
        if tipo == "bitcoin":
            _disparar_analise_bitcoin_background(novo)
        logger.info(
            "Palpita %s: mercado OPEN #%s (via listagem) após resolução de #%s.",
            tipo,
            novo,
            id_mercado_resolvido,
        )
        return
    found = await _descobrir_open_por_ids_consecutivos(session, tipo, id_mercado_resolvido)
    if found is not None:
        _state_last_open_id[tipo] = found
        await _persistir_snapshot_open(session, tipo, found)
        if tipo == "rua":
            _disparar_analise_rua_background(found)
        if tipo == "rodovia":
            _disparar_analise_rodovia_background(found)
        if tipo == "bitcoin":
            _disparar_analise_bitcoin_background(found)
        logger.info(
            "Palpita %s: mercado OPEN #%s (via varredura de ids) após #%s — listagem não bastou.",
            tipo,
            found,
            id_mercado_resolvido,
        )
        return
    _state_last_open_id[tipo] = None
    logger.warning(
        "Palpita %s: nenhum mercado OPEN encontrado após resolução de #%s (listagem + ids %s..%s).",
        tipo,
        id_mercado_resolvido,
        id_mercado_resolvido + 1,
        id_mercado_resolvido + ID_SCAN_MAX,
    )


async def _listar_open_ids_por_tipo(session: aiohttp.ClientSession) -> dict[str, int]:
    items = await list_open_markets_all_pages(session)
    return pick_latest_market_id_per_tipo(items)


async def _persistir_snapshot_open(
    session: aiohttp.ClientSession,
    tipo: str,
    market_id: int,
) -> None:
    """
    Assim que um OPEN é descoberto, grava no SQLite as colunas Mais de / Até.
    """
    try:
        m = await get_market(session, int(market_id))
        if not m:
            return
        sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
        ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
        await db.upsert_palpita_resultado_mercado_aberto(
            tipo,
            int(market_id),
            round_opens_at=m.get("opensAt"),
            round_closes_at=m.get("closesAt"),
            titulo_mercado=m.get("title"),
            slug=m.get("slug"),
            rodovia_local=_rodovia_local_do_mercado(m) if tipo == "rodovia" else None,
            opcao_mais_de_label=ml,
            opcao_ate_label=al,
            opcao_mais_de_id=mid_mais,
            opcao_ate_id=mid_ate,
        )
        # Gera sinal automático para este mercado OPEN (ciclo previsão -> feedback automático no RESOLVED).
        try:
            from smart_signal_generator import gerar_sinal_automatico_mercado

            await gerar_sinal_automatico_mercado(
                tipo_evento=tipo,
                market_id=int(market_id),
                local=_rodovia_local_do_mercado(m) if tipo == "rodovia" else "",
                opcao_mais_de_label=ml,
                opcao_ate_label=al,
            )
        except Exception:
            logger.debug("gerar_sinal_automatico_mercado falhou tipo=%s market_id=%s", tipo, market_id, exc_info=True)
    except Exception:
        logger.debug("persistir snapshot OPEN falhou tipo=%s market_id=%s", tipo, market_id, exc_info=True)


def _anexar_proximo_open_se_existir(tipo: str, open_ids: dict[str, int]) -> None:
    """Atualiza o mercado OPEN seguido para este tipo e dispara análise Rua se aplicável."""
    novo = open_ids.get(tipo)
    if not novo:
        return
    _state_last_open_id[tipo] = novo
    async def _bg_snapshot() -> None:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            await _persistir_snapshot_open(session, tipo, novo)
    asyncio.create_task(_bg_snapshot())
    if tipo == "rua":
        _disparar_analise_rua_background(novo)
    if tipo == "rodovia":
        _disparar_analise_rodovia_background(novo)
    if tipo == "bitcoin":
        _disparar_analise_bitcoin_background(novo)
    logger.info(
        "Palpita %s: mercado OPEN atual #%s (ciclo contínuo).",
        tipo,
        novo,
    )


def _disparar_analise_rua_background(cur_open: Optional[int]) -> None:
    """Quando entra um mercado Rua OPEN novo, corre análise de probabilidade em background."""
    if not cur_open:
        return
    try:
        from rua_ai_probability import disparar_analise_automatica_rua

        asyncio.create_task(disparar_analise_automatica_rua(int(cur_open)))
    except Exception:
        logger.exception("disparar análise Rua em background")


def _disparar_analise_rodovia_background(cur_open: Optional[int]) -> None:
    if not cur_open:
        return
    try:
        from rodovia_ai_probability import disparar_analise_automatica_rodovia

        asyncio.create_task(disparar_analise_automatica_rodovia(int(cur_open)))
    except Exception:
        logger.exception("disparar análise Rodovia em background")


def _disparar_analise_bitcoin_background(cur_open: Optional[int]) -> None:
    if not cur_open:
        return
    try:
        from bitcoin_ai_probability import disparar_analise_automatica_bitcoin

        asyncio.create_task(disparar_analise_automatica_bitcoin(int(cur_open)))
    except Exception:
        logger.exception("disparar análise Bitcoin em background")


def _selection_id_publico(sel: dict[str, Any]) -> Optional[int]:
    """API Palpita: o ID está em `selectionId` ou `id` — deve coincidir com o vencedor/resolução."""
    for key in ("selectionId", "id"):
        v = sel.get(key)
        if v is None:
            continue
        try:
            i = int(v)
            if i > 0:
                return i
        except (TypeError, ValueError):
            continue
    return None


def _classificar_mais_ate(selections: list[dict[str, Any]]) -> tuple[
    Optional[str], Optional[str], Optional[int], Optional[int]
]:
    """
    Identifica pernas «Mais de… / Sobe» vs «Até… / Desce» pelos rótulos.
    Fallback: ordem por position (0 = primeira perna, 1 = segunda).
    """
    if not selections:
        return None, None, None, None
    ordered = sorted(
        (s for s in selections if isinstance(s, dict)),
        key=lambda x: int(x.get("position") or 0),
    )
    mais_l = mais_id = ate_l = ate_id = None
    for s in ordered:
        lab_raw = s.get("label") or s.get("name") or ""
        lab = lab_raw.lower()
        sid_i = _selection_id_publico(s)
        if "sobe" in lab or "mais de" in lab or lab.startswith("mais "):
            mais_l, mais_id = str(lab_raw).strip() or None, sid_i
        elif "desce" in lab or "até" in lab or "ate" in lab:
            ate_l, ate_id = str(lab_raw).strip() or None, sid_i
    if mais_l is None and ordered:
        s0 = ordered[0]
        mais_l = str(s0.get("label") or "").strip() or None
        mais_id = _selection_id_publico(s0)
    if ate_l is None and len(ordered) > 1:
        s1 = ordered[1]
        ate_l = str(s1.get("label") or "").strip() or None
        ate_id = _selection_id_publico(s1)
    return mais_l, ate_l, mais_id, ate_id


def _rodovia_local_do_mercado(market: dict[str, Any]) -> Optional[str]:
    """
    Nome amigável da rodovia (alinha a `rodovia_ai_probability._rodovia_local_from_text`).
    Descrição > título (com «A — B») > slug; evita dependência circular com o módulo de IA.
    """
    def _is_generic(v: str) -> bool:
        s = str(v or "").strip().lower()
        if not s:
            return True
        if "rodovia (5 minutos): quantos carros" in s:
            return True
        return s == "rodovia"

    desc = str(market.get("description") or "").strip()
    if desc:
        for ln in desc.splitlines():
            t = ln.strip()
            if t and not _is_generic(t):
                return t
    title = str(market.get("title") or "").strip()
    if title and not _is_generic(title):
        parts = [p.strip() for p in re.split(r"\s+[—-]\s+", title) if p.strip()]
        if len(parts) >= 2:
            return " — ".join(parts[:2])
        return title
    slug = str(market.get("slug") or "").strip()
    if slug:
        slug_txt = slug.replace("-", " ").strip()
        if not _is_generic(slug_txt):
            return slug_txt
    return None


_resolver_contagem_gravacao = resolver_contagem_gravacao


def _inferir_contagem_por_vencedor_mais_ate(market: dict[str, Any]) -> Optional[int]:
    """
    Heurística **não** usada para gravar contagem no SQLite: o limiar do vencedor
    (N ou N+1) não é a «contagem atual» do live. Mantida para testes ou usos futuros.
    Ordem: `code` …_MAIS_DE_N / …_ATE_N, depois rótulo Mais de / Até.
    """
    wid = winning_selection_id_from_market(market)
    if wid is None:
        return None
    wsel: Optional[dict[str, Any]] = None
    for s in market.get("selections") or []:
        if not isinstance(s, dict):
            continue
        sid = s.get("selectionId") or s.get("id")
        if sid is not None and int(sid) == int(wid):
            wsel = s
            break
    if wsel:
        code = str(wsel.get("code") or "")
        m_code = re.search(r"_MAIS_DE_(\d+)", code, re.I)
        if m_code:
            try:
                return int(m_code.group(1)) + 1
            except ValueError:
                pass
        m_code = re.search(r"_ATE_(\d+)", code, re.I)
        if m_code:
            try:
                return int(m_code.group(1))
            except ValueError:
                pass
    wlabel = (label_for_selection(market, wid) or "").strip()
    m_mais = re.search(r"mais\s+de\s+(\d+)", wlabel, re.I)
    if m_mais:
        try:
            return int(m_mais.group(1)) + 1
        except ValueError:
            return None
    m_ate = re.search(r"at[eé]\s+(\d+)", wlabel, re.I)
    if m_ate:
        try:
            return int(m_ate.group(1))
        except ValueError:
            return None
    return None


async def _resolver_metadata_value_final(
    session: aiohttp.ClientSession,
    market_id: int,
    market: dict[str, Any],
    *,
    max_api_attempts: Optional[int] = None,
    api_delay_sec: Optional[float] = None,
    allow_live_scrape: bool = True,
) -> tuple[Optional[int], dict[str, Any]]:
    """
    Persiste `metadata.valueFinal` quando a Palpita o publica (GET /markets ou HTML /live).
    Re-tenta a API com pausa e, se allow_live_scrape, scrape /live (estrito).
    """
    attempts = (
        max_api_attempts if max_api_attempts is not None else _VALUEFINAL_API_ATTEMPTS
    )
    delay = api_delay_sec if api_delay_sec is not None else _VALUEFINAL_API_DELAY_SEC
    meta = market.get("metadata")
    vf = int_ok(meta.get("valueFinal")) if isinstance(meta, dict) else None
    if vf is not None:
        return vf, market

    slug = str(market.get("slug") or "")
    m = market
    for i in range(attempts):
        if i > 0:
            await asyncio.sleep(delay)
            m2 = await get_market(session, market_id)
        else:
            m2 = m
        if not m2:
            continue
        m = m2
        meta2 = m2.get("metadata")
        if isinstance(meta2, dict):
            vf = int_ok(meta2.get("valueFinal"))
            if vf is not None:
                return vf, m

    if allow_live_scrape:
        vf_sc = await fetch_valuefinal_from_live_pages(session, market_id, slug, force=True)
        if vf_sc is not None:
            merged = dict(m)
            md = dict(merged.get("metadata") or {})
            md["valueFinal"] = vf_sc
            merged["metadata"] = md
            return vf_sc, merged
    return None, m


async def tick_backfill_valuefinal(session: aiohttp.ClientSession) -> int:
    """
    Re-tenta GET /markets + scrape /live (como F5 no DevTools → Network → valueFinal)
    para mercados já gravados com `metadata_value_final` NULL.
    """
    if os.environ.get("PALPITA_VALUEFINAL_BACKFILL", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return 0
    lim = max(1, int(os.environ.get("PALPITA_VALUEFINAL_BACKFILL_LIMITE", "18")))
    ids = await db.listar_market_ids_sem_metadata_value_final(limite=lim)
    if not ids:
        return 0
    n = 0
    for mid in ids:
        try:
            m = await get_market(session, mid)
            if not m:
                continue
            vf, _m2 = await _resolver_metadata_value_final(session, mid, m)
            if vf is None:
                continue
            ok = await db.atualizar_palpita_resultado_metadata_value_final(
                mid, vf, sincronizar_contagem_final=True
            )
            if ok:
                n += 1
                logger.info(
                    "Backfill metadata.valueFinal=%s (market_id=%s) — valor do Network/API",
                    vf,
                    mid,
                )
        except Exception:
            logger.debug("backfill valueFinal market_id=%s", mid, exc_info=True)
    return n


async def tick_reparar_resultado_incompleto(session: aiohttp.ClientSession) -> int:
    """
    Re-fetch GET /markets para linhas com resultado incoerente (API atrasada ou gravação parcial).
    """
    lim = max(1, int(os.environ.get("PALPITA_REPARA_COLETA_LIMITE", "15")))
    pares = await db.listar_market_ids_resultado_incompleto(limite=lim)
    if not pares:
        return 0
    n = 0
    for mid, tipo in pares:
        if tipo not in TIPOS:
            continue
        try:
            m = await get_market(session, mid)
            if not m or str(m.get("status", "")).upper() != "RESOLVED":
                continue
            if await _gravar_mercado_resolvido(tipo, m, session):
                n += 1
        except Exception:
            logger.debug("reparar resultado incompleto market_id=%s", mid, exc_info=True)
    return n


async def tick_reparar_acertos_pendentes() -> int:
    """Reaplica marcar_acerto_* quando o resultado existe mas a análise ficou sem acerto_analise."""
    lim = max(1, int(os.environ.get("PALPITA_REPARA_ACERTOS_LIMITE", "24")))
    pares = await db.listar_reparar_acertos_pendentes(limite=lim)
    if not pares:
        return 0
    n = 0
    for mid, tipo, rid in pares:
        try:
            if tipo == "rua":
                await db.marcar_acerto_analise_apos_resultado_rua(mid, rid)
            elif tipo == "rodovia":
                await db.marcar_acerto_analise_apos_resultado_rodovia(mid, rid)
            elif tipo == "bitcoin":
                await db.marcar_acerto_analise_apos_resultado_bitcoin(mid, rid)
            else:
                continue
            n += 1
        except Exception:
            logger.debug("reparar acertos market_id=%s tipo=%s", mid, tipo, exc_info=True)
    return n


async def tick_backfill_labels_opcoes(session: aiohttp.ClientSession) -> int:
    """
    Preenche labels «Mais de / Até» quando a linha RESOLVED foi gravada sem essas colunas.
    """
    lim = max(1, int(os.environ.get("PALPITA_LABELS_BACKFILL_LIMITE", "18")))
    ids = await db.listar_market_ids_sem_labels_opcoes(limite=lim)
    if not ids:
        return 0
    n = 0
    for mid in ids:
        try:
            m = await get_market(session, mid)
            if not m:
                continue
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
            ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
            wid = winning_selection_id_from_market(m)
            wlabel = label_for_selection(m, int(wid)) if wid is not None else None
            ok = await db.atualizar_palpita_resultado_labels_opcoes(
                mid,
                opcao_mais_de_label=ml,
                opcao_ate_label=al,
                opcao_mais_de_id=mid_mais,
                opcao_ate_id=mid_ate,
                resultado_selection_id=int(wid) if wid is not None else None,
                resultado_label=wlabel,
            )
            if ok:
                n += 1
        except Exception:
            logger.debug("backfill labels opcoes market_id=%s", mid, exc_info=True)
    return n


async def _gravar_mercado_resolvido(
    tipo: str,
    market: dict[str, Any],
    session: aiohttp.ClientSession,
) -> bool:
    mid = market.get("id")
    try:
        mid_i = int(mid)
    except (TypeError, ValueError):
        return False
    if mid_i <= 0:
        return False

    wid = winning_selection_id_from_market(market)
    if wid is None:
        logger.warning("Palpita resultado: mercado %s sem resultSelectionId / vencedor.", mid_i)
        return False
    wlabel = label_for_selection(market, wid)

    sels = [s for s in (market.get("selections") or []) if isinstance(s, dict)]
    ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)

    scrape_before_insert = str(
        os.environ.get("PALPITA_VALUEFINAL_SCRAPE_BEFORE_INSERT", "0")
    ).strip().lower() in ("1", "true", "yes", "on")
    metadata_value_final, market_rich = await _resolver_metadata_value_final(
        session,
        mid_i,
        market,
        max_api_attempts=_PRE_INSERT_API_ATTEMPTS,
        api_delay_sec=_PRE_INSERT_DELAY_SEC,
        allow_live_scrape=scrape_before_insert,
    )

    c_final, c_pass = _resolver_contagem_gravacao(market_rich)
    if metadata_value_final is not None:
        c_final = metadata_value_final
    if c_final is None and c_pass is None and scrape_contagem_from_live_pages_enabled():
        if _POS_RESOLVE_SCRAPE_DELAY_SEC > 0:
            await asyncio.sleep(_POS_RESOLVE_SCRAPE_DELAY_SEC)
        slug = str(market_rich.get("slug") or "")
        scrape_n = await fetch_contagem_live_pages_for_snapshot(
            session, mid_i, slug, force=True
        )
        if scrape_n is not None:
            c_final, c_pass = scrape_n, scrape_n

    payload = json.dumps(market_rich, ensure_ascii=False, default=str)
    inserted = await db.inserir_palpita_resultado_rodada(
        tipo,
        mid_i,
        round_opens_at=market_rich.get("opensAt"),
        round_closes_at=market_rich.get("closesAt"),
        resolved_at=market_rich.get("resolvedAt"),
        titulo_mercado=market_rich.get("title"),
        slug=market_rich.get("slug"),
        rodovia_local=_rodovia_local_do_mercado(market_rich) if tipo == "rodovia" else None,
        opcao_mais_de_label=ml,
        opcao_ate_label=al,
        opcao_mais_de_id=mid_mais,
        opcao_ate_id=mid_ate,
        contagem_final=c_final,
        quantidade_passagens=c_pass,
        metadata_value_final=metadata_value_final,
        resultado_selection_id=int(wid),
        resultado_label=wlabel,
        api_payload_json=payload,
    )
    
    # ════════════════════════════════════════════════════════════════════════════
    # FEEDBACK PARA O MOTOR DE APRENDIZADO INTELIGENTE
    # ════════════════════════════════════════════════════════════════════════════
    try:
        await _enviar_feedback_motor_aprendizado(
            tipo=tipo,
            market_id=mid_i,
            resultado_label=wlabel,
            contagem_final=c_final,
            market_data=market_rich,
        )
    except Exception:
        logger.debug("Erro ao enviar feedback para motor de aprendizado", exc_info=True)
    
    if inserted:
        return True
    # Se já existia snapshot OPEN, atualizar com os campos finais do RESOLVED.
    return await db.atualizar_palpita_resultado_resolucao_completa(
        mid_i,
        round_opens_at=market_rich.get("opensAt"),
        round_closes_at=market_rich.get("closesAt"),
        resolved_at=market_rich.get("resolvedAt"),
        titulo_mercado=market_rich.get("title"),
        slug=market_rich.get("slug"),
        rodovia_local=_rodovia_local_do_mercado(market_rich) if tipo == "rodovia" else None,
        opcao_mais_de_label=ml,
        opcao_ate_label=al,
        opcao_mais_de_id=mid_mais,
        opcao_ate_id=mid_ate,
        contagem_final=c_final,
        quantidade_passagens=c_pass,
        metadata_value_final=metadata_value_final,
        resultado_selection_id=int(wid),
        resultado_label=wlabel,
        api_payload_json=payload,
    )


async def _enviar_feedback_motor_aprendizado(
    tipo: str,
    market_id: int,
    resultado_label: Optional[str],
    contagem_final: Optional[int],
    market_data: dict[str, Any],
) -> None:
    """
    Envia feedback para o motor de aprendizado inteligente quando um resultado é resolvido.
    Isso permite que o sistema aprenda com acertos e erros automaticamente.
    """
    try:
        from intelligent_learning_engine import get_engine
        
        engine = await get_engine()
        
        # Determinar resultado real
        resultado_real = None
        if resultado_label:
            label_lower = resultado_label.lower()
            if "mais" in label_lower or "sobe" in label_lower:
                resultado_real = "mais"
            elif "até" in label_lower or "ate" in label_lower or "desce" in label_lower:
                resultado_real = "ate"
        
        if not resultado_real:
            return
        
        # Extrair local se aplicável
        local = None
        if tipo == "rodovia":
            local = _rodovia_local_do_mercado(market_data)
        elif tipo == "rua":
            titulo = market_data.get("title") or ""
            # Extrair local do título se possível
            if "São Paulo" in titulo or "SP" in titulo:
                local = "São Paulo"
            elif "Rio" in titulo or "RJ" in titulo:
                local = "Rio de Janeiro"
        
        # Registrar resultado no motor
        await engine.registrar_resultado(
            tipo_evento=tipo,
            local=local or "geral",
            resultado_real=resultado_real,
            confianca_prevista=0.5,  # Sem previsão anterior
            dados_extras={
                "market_id": market_id,
                "contagem_final": contagem_final,
            }
        )
        
        logger.debug(
            "Feedback enviado para motor de aprendizado: tipo=%s, resultado=%s, local=%s",
            tipo, resultado_real, local
        )
        
    except ImportError:
        logger.debug("Motor de aprendizado inteligente não disponível")
    except Exception as e:
        logger.debug("Erro no feedback do motor de aprendizado: %s", e)

    # Feedback do gerador smart por market_id (quando houve sinal no OPEN).
    try:
        from smart_signal_generator import registrar_feedback_por_market_id

        res = await registrar_feedback_por_market_id(
            tipo_evento=tipo,
            market_id=market_id,
            resultado_label=resultado_label,
        )
        if res.get("ok"):
            logger.debug(
                "Feedback smart_signal_generator aplicado market_id=%s signal_id=%s",
                market_id,
                res.get("signal_id"),
            )
    except Exception:
        logger.debug("feedback smart_signal_generator falhou market_id=%s", market_id, exc_info=True)


async def tick_resultados_watcher() -> dict[str, Any]:
    global _state_last_open_id

    gravados = 0
    erros: list[str] = []
    backfill_vf = 0
    backfill_labels = 0
    sync_contagem = 0
    reparar_coleta = 0
    reparar_acertos = 0
    reparar_rua_ent = 0

    try:
        sync_contagem = await db.reparar_palpita_contagem_final_de_metadata_value_final()
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            open_ids = await _listar_open_ids_por_tipo(session)

            for tipo in TIPOS:
                cur_open = open_ids.get(tipo)
                prev = _state_last_open_id.get(tipo)

                if cur_open is None:
                    if prev and prev > 0:
                        m_prev = await get_market(session, prev)
                        if (
                            m_prev
                            and str(m_prev.get("status", "")).upper() == "RESOLVED"
                            and await _gravar_mercado_resolvido(tipo, m_prev, session)
                        ):
                            gravados += 1
                        if m_prev and str(m_prev.get("status", "")).upper() == "RESOLVED":
                            await _sincronizar_mercado_aberto_apos_resolucao(session, tipo, prev)
                        else:
                            _state_last_open_id[tipo] = None
                            open_ids = await _listar_open_ids_por_tipo(session)
                            _anexar_proximo_open_se_existir(tipo, open_ids)
                    continue

                if prev is None:
                    _anexar_proximo_open_se_existir(tipo, open_ids)
                    continue

                if cur_open == prev:
                    m_same = await get_market(session, cur_open)
                    if m_same and str(m_same.get("status", "")).upper() == "RESOLVED":
                        if await _gravar_mercado_resolvido(tipo, m_same, session):
                            gravados += 1
                        await _sincronizar_mercado_aberto_apos_resolucao(session, tipo, cur_open)
                    continue

                m_old = await get_market(session, prev)
                if m_old and str(m_old.get("status", "")).upper() == "RESOLVED":
                    if await _gravar_mercado_resolvido(tipo, m_old, session):
                        gravados += 1
                    await _sincronizar_mercado_aberto_apos_resolucao(session, tipo, prev)
                # else: mantém prev até a API marcar RESOLVED (nova rodada já listada)

            reparar_coleta = await tick_reparar_resultado_incompleto(session)
            backfill_vf = await tick_backfill_valuefinal(session)
            backfill_labels = await tick_backfill_labels_opcoes(session)
        reparar_acertos = await tick_reparar_acertos_pendentes()
        lim_re = max(0, int(os.environ.get("PALPITA_REPARA_RUA_ENTRADA_LIMITE", "12")))
        if lim_re > 0:
            try:
                reparar_rua_ent = await db.reparar_rua_esperado_de_entrada_payload(limite=lim_re)
            except Exception:
                logger.debug("reparar_rua_esperado_de_entrada_payload", exc_info=True)
    except Exception as e:
        logger.exception("tick_resultados_watcher")
        erros.append(str(e))

    return {
        "ok": not erros,
        "gravados": gravados,
        "sync_contagem_de_metadata": sync_contagem,
        "reparar_coleta": reparar_coleta,
        "backfill_valuefinal": backfill_vf,
        "backfill_labels_opcoes": backfill_labels,
        "reparar_acertos": reparar_acertos,
        "reparar_rua_entrada_payload": reparar_rua_ent,
        "estado": dict(_state_last_open_id),
        "fonte": public_api_base(),
        "erros": erros,
    }


FOLLOWUP_AFTER_GRAVACAO_SEC = max(
    0.8, float(os.environ.get("PALPITA_RESULTADOS_FOLLOWUP_SEC", "1.0"))
)


async def watcher_background_loop() -> None:
    logger.info(
        "Watcher de resultados Palpita (Rua/Bitcoin/Rodovia) a cada %ss — %s",
        INTERVAL_SEC,
        public_api_base(),
    )
    while True:
        try:
            r = await tick_resultados_watcher()
            if (
                r.get("gravados")
                or r.get("backfill_valuefinal")
                or r.get("backfill_labels_opcoes")
                or r.get("sync_contagem_de_metadata")
                or r.get("reparar_coleta")
                or r.get("reparar_acertos")
                or r.get("reparar_rua_entrada_payload")
            ):
                logger.info(
                    "Palpita resultados: gravados=%s sync_contagem=%s reparar_coleta=%s "
                    "valueFinal_backfill=%s labels_backfill=%s reparar_acertos=%s reparar_rua_ent=%s",
                    r.get("gravados", 0),
                    r.get("sync_contagem_de_metadata", 0),
                    r.get("reparar_coleta", 0),
                    r.get("backfill_valuefinal", 0),
                    r.get("backfill_labels_opcoes", 0),
                    r.get("reparar_acertos", 0),
                    r.get("reparar_rua_entrada_payload", 0),
                )
                # O próximo OPEN pode demorar 1–3s a surgir na listagem após RESOLVED.
                await asyncio.sleep(FOLLOWUP_AFTER_GRAVACAO_SEC)
                r2 = await tick_resultados_watcher()
                if r2.get("gravados") or r2.get("reparar_coleta") or r2.get("backfill_valuefinal"):
                    logger.info(
                        "Palpita resultados (follow-up): gravados=%s reparar_coleta=%s vf_backfill=%s",
                        r2.get("gravados", 0),
                        r2.get("reparar_coleta", 0),
                        r2.get("backfill_valuefinal", 0),
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("watcher_background_loop")
        await asyncio.sleep(INTERVAL_SEC)
