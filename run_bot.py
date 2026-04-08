#!/usr/bin/env python3
"""
run_bot.py — Ponto de entrada principal.
Inicia o bot Telegram E o dashboard web em paralelo.

Uso:
    python run_bot.py              # bot + dashboard (porta 8080)
    python run_bot.py --no-dash    # só o bot
    python run_bot.py --dash-only  # só o dashboard
"""

import sys
import os
import argparse
import importlib.util
import socket

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ── Defaults centralizados + .env (segredos / overrides) ─────────────────────
import config as _app_config

_app_config.load_config(os.path.join(_ROOT, ".env"))

# Fallback legado: só BOT_TOKEN se ainda faltar
if not os.environ.get("BOT_TOKEN"):
    env_file = os.path.join(_ROOT, ".env")
    if os.path.exists(env_file):
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("BOT_TOKEN=") and not line.startswith("#"):
                    os.environ["BOT_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break

if not os.environ.get("BOT_TOKEN"):
    print("❌  BOT_TOKEN não definido.")
    print("    Defina via variável de ambiente ou arquivo .env:")
    print("    echo 'BOT_TOKEN=7xxx:AAA...' > .env")
    sys.exit(1)

# ── Verifica dependências ─────────────────────────────────────────────────────
REQUIRED = [("telegram","python-telegram-bot"),("aiohttp","aiohttp"),
            ("aiosqlite","aiosqlite"),("cryptography","cryptography"),
            ("numpy","numpy"),("fastapi","fastapi"),("uvicorn","uvicorn")]
missing = [pkg for mod, pkg in REQUIRED if importlib.util.find_spec(mod) is None]
if missing:
    print(f"❌  Dependências ausentes: {', '.join(missing)}")
    print(f"    pip install {' '.join(missing)}")
    sys.exit(1)

os.makedirs("data", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# ── Parse args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--no-dash",    action="store_true", help="Não inicia o dashboard")
parser.add_argument("--dash-only",  action="store_true", help="Só o dashboard")
parser.add_argument(
    "--port",
    type=int,
    default=int((os.environ.get("DASHBOARD_PORT") or "8080").strip()),
    help="Porta do dashboard (default: DASHBOARD_PORT ou 8080)",
)
parser.add_argument(
    "--host",
    type=str,
    default=(os.environ.get("DASHBOARD_HOST") or "0.0.0.0").strip(),
    help="Host do dashboard (default: DASHBOARD_HOST ou 0.0.0.0)",
)
args = parser.parse_args()

if not args.no_dash:
    try:
        import chromadb  # noqa: F401 — opcional; hub em / grava em ChromaDB
    except ImportError:
        print(
            "ℹ️  chromadb não instalado: a página inicial (/) grava os três eventos no banco vetorial. "
            "Instale com: pip install chromadb"
        )

# ── Inicia ────────────────────────────────────────────────────────────────────
import asyncio
import threading
import logging
import local_ai_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/bot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def start_dashboard(host: str, port: int):
    """Inicia o FastAPI/uvicorn em thread separada."""
    import uvicorn
    # Sempre importa dashboard_api da pasta deste repositório (evita módulo errado no PYTHONPATH).
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    uvicorn.run(
        "dashboard_api:app",
        host=host,
        port=port,
        log_level="warning",
        reload=False,
    )


def _lan_ip_guess() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
        finally:
            sock.close()
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"


def main():
    token_preview = os.environ["BOT_TOKEN"][-8:]
    print(f"\n{'='*55}")
    print(f"  🤖  PALPITA BOT — Iniciando")
    print(f"{'='*55}")
    print(f"  Token  : ...{token_preview}")
    if not args.no_dash and not args.dash_only:
        lan_ip = _lan_ip_guess()
        print(f"  Dashboard local : http://localhost:{args.port}")
        print(f"  Dashboard rede  : http://{lan_ip}:{args.port}")
        if args.host not in ("0.0.0.0", "::"):
            print(f"  Bind host       : {args.host}")
    print(f"{'='*55}\n")

    # Garante que o servidor de IA local esteja ativo no arranque.
    try:
        ok_local_ai = local_ai_server.ensure_local_ai_running()
        if ok_local_ai:
            logger.info("IA local pronta para uso (chat/consistência/probabilidade).")
        else:
            logger.warning(
                "IA local indisponível no arranque; sistema seguirá com fallback estatístico onde aplicável."
            )
    except Exception:
        logger.exception("Falha ao verificar/iniciar IA local no arranque")

    if not args.dash_only:
        # Bot também roda o coletor; o dashboard no mesmo processo não duplica a tarefa.
        os.environ["PREVISAO_BOT_COLLECTOR"] = "1"
        # Dashboard em thread separada
        if not args.no_dash:
            dash_thread = threading.Thread(
                target=start_dashboard, args=(args.host, args.port), daemon=True
            )
            dash_thread.start()
            logger.info(f"Dashboard iniciado em http://{args.host}:{args.port}")

        # Bot Telegram no thread principal
        from bot import main as bot_main
        bot_main()
    else:
        # Só dashboard (modo desenvolvimento)
        logger.info(f"Modo dashboard-only em http://{args.host}:{args.port}")
        start_dashboard(args.host, args.port)


if __name__ == "__main__":
    main()
