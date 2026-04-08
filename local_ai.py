"""
Cliente de IA local (servidor proprio), sem uso de APIs de terceiros.
Compativel com Ollama HTTP API: POST /api/chat.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)

LOCAL_AI_BASE_URL = (os.environ.get("LOCAL_AI_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
LOCAL_AI_CHAT_URL = os.environ.get("LOCAL_AI_CHAT_URL") or f"{LOCAL_AI_BASE_URL}/api/chat"
LOCAL_AI_MODEL = os.environ.get("LOCAL_AI_MODEL") or "qwen2.5:7b-instruct"


def local_ai_habilitada() -> bool:
    raw = (os.environ.get("LOCAL_AI_ENABLED") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _timeout() -> aiohttp.ClientTimeout:
    try:
        total = float(os.environ.get("LOCAL_AI_TIMEOUT_SEC", "180"))
    except (TypeError, ValueError):
        total = 180.0
    total = max(20.0, min(600.0, total))
    return aiohttp.ClientTimeout(total=total, connect=min(30.0, total * 0.2))


def _sampling_options(temperature: float, max_tokens: int) -> dict[str, Any]:
    try:
        top_p = float(os.environ.get("LOCAL_AI_TOP_P", "0.88"))
    except (TypeError, ValueError):
        top_p = 0.88
    top_p = max(0.5, min(1.0, top_p))
    try:
        top_k = int(os.environ.get("LOCAL_AI_TOP_K", "40"))
    except (TypeError, ValueError):
        top_k = 40
    top_k = max(1, min(200, top_k))
    try:
        rep = float(os.environ.get("LOCAL_AI_REPETITION_PENALTY", "1.15"))
    except (TypeError, ValueError):
        rep = 1.15
    rep = max(1.0, min(2.0, rep))
    return {
        "temperature": max(0.0, min(1.0, float(temperature))),
        "top_p": top_p,
        "top_k": top_k,
        "repeat_penalty": rep,
        "num_predict": max(128, min(8192, int(max_tokens))),
    }


async def chat_text(
    system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1200
) -> Optional[str]:
    if not local_ai_habilitada():
        return None
    payload: dict[str, Any] = {
        "model": (os.environ.get("LOCAL_AI_MODEL") or LOCAL_AI_MODEL).strip(),
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": _sampling_options(temperature, max_tokens),
    }
    url = (os.environ.get("LOCAL_AI_CHAT_URL") or LOCAL_AI_CHAT_URL).strip()
    try:
        async with aiohttp.ClientSession(timeout=_timeout()) as session:
            async with session.post(
                url, json=payload, headers={"Content-Type": "application/json"}
            ) as resp:
                raw = await resp.json(content_type=None)
                if resp.status != 200:
                    logger.warning("Local AI HTTP %s: %s", resp.status, raw)
                    return None
                msg = (raw.get("message") or {}) if isinstance(raw, dict) else {}
                txt = msg.get("content")
                if isinstance(txt, str) and txt.strip():
                    return txt.strip()
                return None
    except Exception:
        logger.exception("Local AI chat_text")
        return None


async def chat_messages(
    messages: list[dict[str, str]], *, temperature: float = 0.2, max_tokens: int = 900
) -> tuple[Optional[str], str]:
    if not local_ai_habilitada():
        return None, "local_ai_desligada"
    safe_msgs: list[dict[str, str]] = []
    for m in messages[-20:]:
        role = str(m.get("role") or "user").strip().lower()
        if role not in {"system", "user", "assistant"}:
            role = "user"
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        safe_msgs.append({"role": role, "content": content})
    if not safe_msgs:
        return None, "mensagens_vazias"

    payload: dict[str, Any] = {
        "model": (os.environ.get("LOCAL_AI_MODEL") or LOCAL_AI_MODEL).strip(),
        "stream": False,
        "messages": safe_msgs,
        "options": _sampling_options(temperature, max_tokens),
    }
    url = (os.environ.get("LOCAL_AI_CHAT_URL") or LOCAL_AI_CHAT_URL).strip()
    try:
        async with aiohttp.ClientSession(timeout=_timeout()) as session:
            async with session.post(
                url, json=payload, headers={"Content-Type": "application/json"}
            ) as resp:
                raw = await resp.json(content_type=None)
                if resp.status != 200:
                    logger.warning("Local AI HTTP %s: %s", resp.status, raw)
                    if isinstance(raw, dict):
                        err = str(raw.get("error") or "").strip()
                        if err:
                            if resp.status == 404 and "not found" in err.lower():
                                return None, f"modelo_nao_encontrado: {err}"
                            return None, f"HTTP {resp.status}: {err}"
                    return None, f"HTTP {resp.status}"
                msg = (raw.get("message") or {}) if isinstance(raw, dict) else {}
                txt = msg.get("content")
                if isinstance(txt, str) and txt.strip():
                    return txt.strip(), "ok"
                return None, "conteudo_vazio"
    except Exception:
        logger.exception("Local AI chat_messages")
        return None, "erro_rede"


def extract_json_obj(texto: str) -> Optional[dict[str, Any]]:
    t = (texto or "").strip()
    if not t:
        return None
    if "```" in t:
        for p in t.split("```"):
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{"):
                t = p
                break
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(t[i : j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None
