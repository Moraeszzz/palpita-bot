"""
Gerenciamento do servidor de IA local (ex.: Ollama) no arranque do bot.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import Optional
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import local_ai as lai

logger = logging.getLogger(__name__)

# True somente se, neste processo, ensure_local_ai_running iniciou o servidor (ex.: ollama serve).
_auto_started_boot: bool = False


def _health_url() -> str:
    base = (os.environ.get("LOCAL_AI_BASE_URL") or lai.LOCAL_AI_BASE_URL).rstrip("/")
    return base + "/api/tags"


def is_local_ai_online(timeout_sec: float = 2.5) -> bool:
    url = _health_url()
    req = Request(url, method="GET")
    try:
        with urlopen(req, timeout=max(0.5, float(timeout_sec))) as resp:
            return int(getattr(resp, "status", 0) or 0) == 200
    except Exception:
        return False


def _default_start_command() -> list[str]:
    if os.name == "nt":
        return ["ollama", "serve"]
    return ["ollama", "serve"]


def _start_command_from_env() -> list[str]:
    raw = (os.environ.get("LOCAL_AI_START_COMMAND") or "").strip()
    if not raw:
        return _default_start_command()
    # tokenização simples por espaços (suficiente para comandos típicos)
    return [p for p in raw.split(" ") if p.strip()]


def _start_server_process() -> Optional[subprocess.Popen]:
    cmd = _start_command_from_env()
    if not cmd:
        return None
    kwargs: dict = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
        "cwd": os.getcwd(),
    }
    if os.name == "nt":
        # Mantém processo independente do terminal atual.
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
    try:
        return subprocess.Popen(cmd, **kwargs)
    except Exception as e:
        logger.warning("Falha ao iniciar servidor local AI com %s: %s", cmd, e)
        return None


def ensure_local_ai_running() -> bool:
    """
    Garante servidor local ativo antes de iniciar o bot/dashboard.
    Retorna True se online no final.
    """
    global _auto_started_boot

    if not lai.local_ai_habilitada():
        logger.info("IA local desligada (LOCAL_AI_ENABLED=0).")
        return False

    if is_local_ai_online():
        logger.info("IA local já está online em %s", _health_url())
        return True

    auto = (os.environ.get("LOCAL_AI_AUTO_START") or "1").strip().lower()
    if auto in {"0", "false", "no", "off"}:
        logger.warning("IA local offline e auto-start desativado (LOCAL_AI_AUTO_START=0).")
        return False

    proc = _start_server_process()
    if proc is None:
        return False

    try:
        wait_sec = float(os.environ.get("LOCAL_AI_START_WAIT_SEC", "25"))
    except (TypeError, ValueError):
        wait_sec = 25.0
    wait_sec = max(3.0, min(120.0, wait_sec))
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        if is_local_ai_online():
            _auto_started_boot = True
            logger.info("IA local iniciada com sucesso em %s", _health_url())
            return True
        time.sleep(0.6)

    logger.warning(
        "Servidor IA local não respondeu após %.1fs (URL health: %s).",
        wait_sec,
        _health_url(),
    )
    return False


def get_local_ai_status_for_api() -> dict:
    """
    Snapshot para GET /api/status: online, modelo e se foi auto-iniciada neste arranque.
    """
    hab = lai.local_ai_habilitada()
    modelo = (os.environ.get("LOCAL_AI_MODEL") or lai.LOCAL_AI_MODEL).strip()
    base = (os.environ.get("LOCAL_AI_BASE_URL") or lai.LOCAL_AI_BASE_URL).rstrip("/")
    online = is_local_ai_online() if hab else False
    return {
        "habilitada": hab,
        "online": online,
        "modelo": modelo,
        "base_url": base,
        "auto_iniciada_no_boot": bool(_auto_started_boot),
    }
