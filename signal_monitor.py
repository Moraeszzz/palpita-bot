#!/usr/bin/env python3
"""
signal_monitor.py — Monitoramento de sinais em tempo real.

Monitora mercados abertos e gera sinais automaticamente quando
um novo mercado é detectado.

Uso:
    python signal_monitor.py
    python signal_monitor.py --intervalo 30  # Checar a cada 30 segundos
    python signal_monitor.py --telegram      # Enviar notificações (requer BOT_TOKEN)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Optional

import aiohttp

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Importações do projeto
try:
    import database as db
    from api_client import REQUEST_TIMEOUT
    from palpita_public import (
        get_market,
        list_open_markets_all_pages,
        pick_latest_market_id_per_tipo,
    )
    from signal_generator import gerar_sinal_rua, log_sinal
    from palpita_resultados_watcher import _classificar_mais_ate
except ImportError as e:
    logger.error(f"Erro ao importar módulos: {e}")
    logger.error("Execute este script da pasta raiz do projeto.")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES
# ═══════════════════════════════════════════════════════════════════════════════

INTERVALO_PADRAO = int(os.environ.get("SIGNAL_MONITOR_INTERVALO", "15"))
TELEGRAM_BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


# ═══════════════════════════════════════════════════════════════════════════════
# ESTADO DO MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

_mercados_processados: set[int] = set()
_ultimo_sinal: dict[str, Any] = {}


# ═══════════════════════════════════════════════════════════════════════════════
# TELEGRAM (OPCIONAL)
# ═══════════════════════════════════════════════════════════════════════════════

async def enviar_telegram(mensagem: str) -> bool:
    """Envia mensagem para o Telegram (se configurado)."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": mensagem,
        "parse_mode": "HTML",
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=10) as resp:
                return resp.status == 200
    except Exception as e:
        logger.warning(f"Erro ao enviar Telegram: {e}")
        return False


def formatar_sinal_telegram(sinal: dict[str, Any], market_id: int) -> str:
    """Formata o sinal para envio no Telegram."""
    emoji = "🟢" if sinal.get("confianca", 0) >= 70 else "🟡" if sinal.get("confianca", 0) >= 50 else "🔴"
    
    msg = f"""
{emoji} <b>SINAL RUA #{market_id}</b>

📊 <b>{sinal.get('sinal', 'N/A')}</b>
📈 Confiança: {sinal.get('confianca', 0)}%
🎯 Score: {sinal.get('score', 0):.3f}
🛡️ Regra: {sinal.get('regra_aplicada') or 'Combinado'}

💬 {sinal.get('motivo', '')}

⏰ {datetime.now().strftime('%H:%M:%S')}
"""
    return msg.strip()


# ═══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES PRINCIPAIS
# ═══════════════════════════════════════════════════════════════════════════════

def _inteiro_primeiro_numero(texto: Optional[str]) -> Optional[int]:
    """Extrai primeiro número de uma string."""
    import re
    if not texto:
        return None
    m = re.search(r"(\d{1,4})", str(texto))
    return int(m.group(1)) if m else None


async def verificar_mercados(enviar_notificacao: bool = False) -> Optional[dict[str, Any]]:
    """
    Verifica mercados abertos e gera sinal para novos mercados.
    
    Returns:
        Sinal gerado (se houver novo mercado) ou None
    """
    global _mercados_processados, _ultimo_sinal
    
    try:
        async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
            # Listar mercados abertos
            items = await list_open_markets_all_pages(session)
            ids = pick_latest_market_id_per_tipo(items)
            
            mid = ids.get("rua")
            if not mid:
                logger.debug("Nenhum mercado RUA aberto no momento")
                return None
            
            mid = int(mid)
            
            # Verificar se já processamos este mercado
            if mid in _mercados_processados:
                logger.debug(f"Mercado #{mid} já processado")
                return None
            
            # Buscar detalhes do mercado
            m = await get_market(session, mid)
            if not m:
                logger.warning(f"Não foi possível obter mercado #{mid}")
                return None
            
            # Extrair limiares
            sels = [s for s in (m.get("selections") or []) if isinstance(s, dict)]
            ml, al, mid_mais, mid_ate = _classificar_mais_ate(sels)
            n_mais = _inteiro_primeiro_numero(ml)
            n_ate = _inteiro_primeiro_numero(al)
            
            if n_mais is None or n_ate is None:
                logger.warning(f"Limiares inválidos para mercado #{mid}")
                return None
            
            logger.info(f"🆕 Novo mercado detectado: #{mid} | Mais de {n_mais} / Até {n_ate}")
            
            # Gerar sinal
            sinal = await gerar_sinal_rua(
                market_id=mid,
                mais_de_lim=n_mais,
                ate_lim=n_ate,
            )
            
            # Marcar como processado
            _mercados_processados.add(mid)
            _ultimo_sinal = sinal
            
            # Log do sinal
            log_sinal(sinal)
            
            # Imprimir no console
            print("\n" + "=" * 60)
            print(f"  🎯 SINAL PARA MERCADO #{mid}")
            print("=" * 60)
            print(f"  📊 Sinal: {sinal.get('sinal')}")
            print(f"  📈 Confiança: {sinal.get('confianca')}%")
            print(f"  🎯 Score: {sinal.get('score', 0):.4f}")
            print(f"  🛡️ Regra: {sinal.get('regra_aplicada') or 'Combinado'}")
            print(f"  💬 Motivo: {sinal.get('motivo')}")
            print("=" * 60 + "\n")
            
            # Enviar notificação Telegram (se configurado)
            if enviar_notificacao:
                msg = formatar_sinal_telegram(sinal, mid)
                if await enviar_telegram(msg):
                    logger.info("📱 Notificação enviada para Telegram")
            
            return sinal
    
    except Exception as e:
        logger.error(f"Erro ao verificar mercados: {e}")
        return None


async def limpar_mercados_antigos():
    """Remove mercados antigos do cache para liberar memória."""
    global _mercados_processados
    
    # Manter apenas os últimos 100 mercados
    if len(_mercados_processados) > 100:
        # Ordenar e manter os 50 mais recentes
        _mercados_processados = set(sorted(_mercados_processados)[-50:])
        logger.debug("Cache de mercados limpo")


async def loop_monitoramento(intervalo: int, telegram: bool):
    """Loop principal de monitoramento."""
    logger.info(f"🚀 Iniciando monitoramento de sinais (intervalo: {intervalo}s)")
    
    if telegram and TELEGRAM_BOT_TOKEN:
        logger.info("📱 Notificações Telegram ativadas")
        await enviar_telegram("🤖 Monitor de sinais iniciado!")
    
    ciclo = 0
    while True:
        try:
            ciclo += 1
            
            # Verificar mercados
            sinal = await verificar_mercados(enviar_notificacao=telegram)
            
            # Limpar cache periodicamente
            if ciclo % 20 == 0:
                await limpar_mercados_antigos()
            
            # Log de status periódico
            if ciclo % 10 == 0:
                logger.info(f"⏳ Ciclo {ciclo} | Mercados processados: {len(_mercados_processados)}")
        
        except asyncio.CancelledError:
            logger.info("⛔ Monitoramento interrompido")
            break
        except Exception as e:
            logger.error(f"Erro no ciclo {ciclo}: {e}")
        
        await asyncio.sleep(intervalo)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Monitoramento de sinais em tempo real",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python signal_monitor.py
  python signal_monitor.py --intervalo 30
  python signal_monitor.py --telegram
  
Variáveis de ambiente:
  SIGNAL_MONITOR_INTERVALO  Intervalo em segundos (default: 15)
  BOT_TOKEN                 Token do bot Telegram (opcional)
  TELEGRAM_CHAT_ID          ID do chat Telegram (opcional)
        """,
    )
    
    parser.add_argument(
        "--intervalo", "-i",
        type=int,
        default=INTERVALO_PADRAO,
        help=f"Intervalo entre verificações em segundos (default: {INTERVALO_PADRAO})",
    )
    
    parser.add_argument(
        "--telegram", "-t",
        action="store_true",
        help="Enviar notificações para Telegram",
    )
    
    parser.add_argument(
        "--uma-vez", "-1",
        action="store_true",
        help="Executar apenas uma vez (sem loop)",
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Modo verbose (mais logs)",
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    print("""
╔═══════════════════════════════════════════════════════════╗
║           🎯 MONITOR DE SINAIS - PALPITA BOT 🎯           ║
╠═══════════════════════════════════════════════════════════╣
║  Monitorando mercados RUA para gerar sinais automáticos   ║
║  Pressione Ctrl+C para parar                              ║
╚═══════════════════════════════════════════════════════════╝
    """)
    
    if args.uma_vez:
        # Executar apenas uma vez
        asyncio.run(verificar_mercados(enviar_notificacao=args.telegram))
    else:
        # Loop contínuo
        try:
            asyncio.run(loop_monitoramento(args.intervalo, args.telegram))
        except KeyboardInterrupt:
            print("\n\n👋 Monitor encerrado pelo usuário")


if __name__ == "__main__":
    main()
