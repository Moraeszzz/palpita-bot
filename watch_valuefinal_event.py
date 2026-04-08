"""
Watcher dedicado de valueFinal por market_id.

Lógica:
1) Recebe um market_id (ou descobre o OPEN mais recente por tipo).
2) Fica monitorando status do mercado até RESOLVED.
3) Quando resolver, tenta metadata.valueFinal via API e fallback scrape da página /live.
4) Atualiza o banco (metadata_value_final e contagem_final) para o market_id.

Uso:
  python watch_valuefinal_event.py --market-id 28083
  python watch_valuefinal_event.py --tipo rua
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Optional

import aiohttp

import database as db
from api_client import REQUEST_TIMEOUT
from palpita_live_scrape import fetch_valuefinal_from_live_pages
from palpita_public import (
    get_market,
    list_open_markets_all_pages,
    pick_latest_market_id_per_tipo,
    tipo_evento_principal,
)
from palpita_resultados_watcher import _classificar_mais_ate
from utils.market_resolution import label_for_selection, winning_selection_id_from_market

log = logging.getLogger("watch_valuefinal_event")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


async def _resolver_valuefinal(
    session: aiohttp.ClientSession,
    market_id: int,
    *,
    api_attempts: int,
    api_delay_sec: float,
) -> tuple[Optional[int], Optional[dict]]:
    m = await get_market(session, market_id)
    if not m:
        return None, None

    # 1) tentativa direta API
    for i in range(max(1, api_attempts)):
        mm = m if i == 0 else await get_market(session, market_id)
        if mm:
            m = mm
            meta = mm.get("metadata")
            if isinstance(meta, dict):
                v = meta.get("valueFinal")
                try:
                    if v is not None:
                        n = int(float(v))
                        if 0 <= n <= 99999:
                            return n, mm
                except (TypeError, ValueError):
                    pass
        if i + 1 < api_attempts:
            await asyncio.sleep(max(0.4, api_delay_sec))

    # 2) fallback scrape /live (equivalente ao F5 no Network e busca por valueFinal)
    slug = str((m or {}).get("slug") or "")
    vf = await fetch_valuefinal_from_live_pages(session, market_id, slug, force=True)
    if vf is not None:
        merged = dict(m or {})
        md = dict(merged.get("metadata") or {})
        md["valueFinal"] = vf
        merged["metadata"] = md
        return vf, merged
    return None, m


async def _descobrir_market_open_por_tipo(
    session: aiohttp.ClientSession, tipo: str
) -> Optional[int]:
    items = await list_open_markets_all_pages(session)
    ids = pick_latest_market_id_per_tipo(items)
    mid = ids.get(tipo)
    return int(mid) if mid else None


async def watch_market(
    market_id: int,
    *,
    poll_sec: float = 4.0,
    api_attempts: int = 10,
    api_delay_sec: float = 2.5,
) -> int:
    await db.init_db()
    log.info("Acompanhando market_id=%s até RESOLVED...", market_id)
    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        while True:
            m = await get_market(session, market_id)
            if not m:
                log.warning("GET /markets/%s sem resposta válida; tentando de novo...", market_id)
                await asyncio.sleep(max(1.0, poll_sec))
                continue

            status = str(m.get("status") or "").upper()
            tipo = tipo_evento_principal(
                str(m.get("title") or ""),
                str(m.get("slug") or ""),
                market_id=market_id,
            )
            log.info("market_id=%s status=%s tipo=%s", market_id, status or "?", tipo or "?")

            if status == "RESOLVED":
                m_final = m
                vf, _m = await _resolver_valuefinal(
                    session,
                    market_id,
                    api_attempts=api_attempts,
                    api_delay_sec=api_delay_sec,
                )
                if _m:
                    m_final = _m
                if vf is None:
                    log.error("RESOLVED, mas valueFinal ainda indisponível (market_id=%s).", market_id)
                    return 2
                sels = [s for s in (m_final.get("selections") or []) if isinstance(s, dict)]
                ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
                wid = winning_selection_id_from_market(m_final) or 0
                wlabel = label_for_selection(m_final, int(wid)) if wid else "—"
                ok = await db.atualizar_palpita_resultado_metadata_value_final(
                    market_id, vf, sincronizar_contagem_final=True
                )
                # Garante colunas Mais de / Até preenchidas, mesmo se a linha já existia.
                await db.atualizar_palpita_resultado_labels_opcoes(
                    market_id,
                    opcao_mais_de_label=ml,
                    opcao_ate_label=al,
                    opcao_mais_de_id=mid_mais,
                    opcao_ate_id=mid_ate,
                    resultado_selection_id=int(wid) if wid else None,
                    resultado_label=wlabel,
                )
                # Se ainda não existe linha em palpita_resultado_rodada, cria com dados mínimos do mercado.
                if not ok:
                    tipo_ev = tipo or "rua"
                    inserted = await db.inserir_palpita_resultado_rodada(
                        tipo_ev,
                        market_id,
                        round_opens_at=m_final.get("opensAt"),
                        round_closes_at=m_final.get("closesAt"),
                        resolved_at=m_final.get("resolvedAt"),
                        titulo_mercado=m_final.get("title"),
                        slug=m_final.get("slug"),
                        opcao_mais_de_label=ml,
                        opcao_ate_label=al,
                        opcao_mais_de_id=mid_mais,
                        opcao_ate_id=mid_ate,
                        contagem_final=vf,
                        quantidade_passagens=vf,
                        metadata_value_final=vf,
                        resultado_selection_id=int(wid),
                        resultado_label=wlabel,
                        api_payload_json="{}",
                    )
                    if inserted:
                        ok = True
                log.info(
                    "FINAL market_id=%s valueFinal=%s gravado_db=%s",
                    market_id,
                    vf,
                    "sim" if ok else "não (linha pode não existir ainda)",
                )
                return 0

            await asyncio.sleep(max(1.0, poll_sec))


async def watch_tipo_forever(
    tipo: str,
    *,
    scan_open_sec: float = 8.0,
    poll_sec: float = 4.0,
    api_attempts: int = 10,
    api_delay_sec: float = 2.5,
) -> None:
    """
    Loop contínuo:
    - descobre o OPEN atual do tipo;
    - acompanha esse market_id até RESOLVED;
    - volta a descobrir o próximo OPEN.
    """
    ultimo_mid: Optional[int] = None
    while True:
        try:
            async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
                mid = await _descobrir_market_open_por_tipo(session, tipo)
            if not mid:
                await asyncio.sleep(max(2.0, scan_open_sec))
                continue
            if mid != ultimo_mid:
                log.info("Daemon valueFinal: tipo=%s market_id OPEN=%s", tipo, mid)
                ultimo_mid = mid
            rc = await watch_market(
                mid,
                poll_sec=poll_sec,
                api_attempts=api_attempts,
                api_delay_sec=api_delay_sec,
            )
            if rc != 0:
                log.warning("Daemon valueFinal: tipo=%s market_id=%s terminou com rc=%s", tipo, mid, rc)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("watch_tipo_forever tipo=%s", tipo)
        await asyncio.sleep(max(1.5, scan_open_sec))


async def watch_daemon_forever(
    *,
    tipos: tuple[str, ...] = ("rua", "bitcoin", "rodovia"),
    scan_open_sec: float = 8.0,
    poll_sec: float = 4.0,
    api_attempts: int = 10,
    api_delay_sec: float = 2.5,
) -> None:
    tasks = [
        asyncio.create_task(
            watch_tipo_forever(
                t,
                scan_open_sec=scan_open_sec,
                poll_sec=poll_sec,
                api_attempts=api_attempts,
                api_delay_sec=api_delay_sec,
            )
        )
        for t in tipos
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main_async(args: argparse.Namespace) -> int:
    if args.daemon:
        tipos = tuple(args.tipos)
        log.info("Daemon valueFinal ativo para tipos=%s", ",".join(tipos))
        await watch_daemon_forever(
            tipos=tipos,
            scan_open_sec=args.scan_open_sec,
            poll_sec=args.poll_sec,
            api_attempts=args.api_attempts,
            api_delay_sec=args.api_delay_sec,
        )
        return 0

    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        if args.market_id:
            mid = int(args.market_id)
        else:
            mid = await _descobrir_market_open_por_tipo(session, args.tipo)
            if not mid:
                log.error("Não encontrei mercado OPEN para tipo=%s", args.tipo)
                return 1
            log.info("Market OPEN descoberto automaticamente: market_id=%s (tipo=%s)", mid, args.tipo)

    return await watch_market(
        mid,
        poll_sec=args.poll_sec,
        api_attempts=args.api_attempts,
        api_delay_sec=args.api_delay_sec,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Monitora mercado e coleta valueFinal automaticamente ao RESOLVED."
    )
    p.add_argument("--market-id", type=int, default=None, help="ID do mercado para acompanhar")
    p.add_argument(
        "--tipo",
        choices=["rua", "bitcoin", "rodovia"],
        default="rua",
        help="Usado quando --market-id não é informado",
    )
    p.add_argument("--poll-sec", type=float, default=4.0, help="Intervalo de polling")
    p.add_argument("--scan-open-sec", type=float, default=8.0, help="Intervalo para redescobrir OPEN no daemon")
    p.add_argument("--api-attempts", type=int, default=10, help="Tentativas API para valueFinal")
    p.add_argument("--api-delay-sec", type=float, default=2.5, help="Delay entre tentativas API")
    p.add_argument("--daemon", action="store_true", help="Roda continuamente para novos eventos")
    p.add_argument(
        "--tipos",
        nargs="*",
        default=["rua", "bitcoin", "rodovia"],
        choices=["rua", "bitcoin", "rodovia"],
        help="Tipos monitorados no daemon",
    )
    p.add_argument("--verbose", action="store_true", help="Log detalhado")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    _setup_logging(args.verbose)
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())

