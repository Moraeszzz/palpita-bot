"""
Análise breve de consistência dos dados históricos (Rua / Rodovia / Bitcoin)
via IA local (servidor próprio).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import database as db
import local_ai as lai

try:
    import config as _app_config

    _app_config.load_config()
except ImportError:
    try:
        from dotenv import load_dotenv

        _ROOT_HUB_IA = os.path.dirname(os.path.abspath(__file__))
        load_dotenv(os.path.join(_ROOT_HUB_IA, ".env"))
    except ImportError:
        pass

logger = logging.getLogger(__name__)

def _modelo_local() -> str:
    return (os.environ.get("LOCAL_AI_MODEL") or lai.LOCAL_AI_MODEL).strip()


def _truncar_prompt_user(texto: str, max_chars: int) -> str:
    if len(texto) <= max_chars:
        return texto
    return (
        texto[: max_chars - 96]
        + "\n\n[… texto truncado por limite do modelo …]\n"
    )


def _acerto_row(r: dict[str, Any], tipo: str) -> Optional[str]:
    if tipo == "rua":
        return r.get("analise_acerto")
    if tipo == "rodovia":
        return r.get("rodovia_analise_acerto")
    if tipo == "bitcoin":
        return r.get("bitcoin_analise_acerto")
    return None


async def _resumo_tipo(tipo: str, limite: int = 100) -> str:
    rows = await db.listar_palpita_resultados(tipo_evento=tipo, limite=limite)
    n = len(rows)
    if n == 0:
        return f"### {tipo.upper()}\n- Nenhuma linha no histórico recente.\n"

    resolvidos = [
        r
        for r in rows
        if r.get("resultado_selection_id") and int(r.get("resultado_selection_id") or 0) > 0
    ]
    nr = len(resolvidos)
    sem_label = sum(
        1
        for r in resolvidos
        if not r.get("resultado_label") or str(r.get("resultado_label")).strip() in ("", "—")
    )
    sem_vf = sum(1 for r in resolvidos if r.get("metadata_value_final") is None)
    sem_cont = sum(1 for r in resolvidos if r.get("contagem_final") is None)
    sem_ambos_vf_cont = sum(
        1
        for r in resolvidos
        if r.get("metadata_value_final") is None and r.get("contagem_final") is None
    )

    certo = err = ind = pend = 0
    for r in resolvidos:
        a = _acerto_row(r, tipo)
        if a == "CERTO":
            certo += 1
        elif a == "ERRADO":
            err += 1
        elif a == "INDETERMINADO":
            ind += 1
        elif a is None or str(a).strip() == "":
            pend += 1

    n_decidivel = certo + err
    pct_certo_sobre_err: Optional[float] = None
    if n_decidivel > 0:
        pct_certo_sobre_err = round(100.0 * certo / float(n_decidivel), 1)

    amostra_ids = [r.get("market_id") for r in rows[:12] if r.get("market_id")]

    linha_taxa = (
        f"- Acertos da análise (entrada vs resultado): CERTO={certo}, ERRADO={err}, "
        f"INDETERMINADO={ind}, sem marcação ainda={pend}\n"
    )
    if pct_certo_sobre_err is not None:
        linha_taxa += (
            f"- Taxa CERTO entre decisões (só CERTO+ERRADO): {pct_certo_sobre_err}% "
            f"(n={n_decidivel}; exclui INDETERMINADO e sem marcação)\n"
        )

    return (
        f"### {tipo.upper()}\n"
        f"- Linhas listadas (limite): {n}\n"
        f"- Com resultado oficial (selection_id>0): {nr}\n"
        f"- Entre resolvidos: sem resultado_label útil: {sem_label}\n"
        f"- Campos numéricos: sem metadata_valueFinal: {sem_vf}; sem contagem_final: {sem_cont}; "
        f"ambos nulos: {sem_ambos_vf_cont}\n"
        f"{linha_taxa}"
        f"- Amostra de market_id (mais recentes): {amostra_ids}\n"
    )


def _fallback_sem_local_ai(blocos: list[str]) -> str:
    return (
        "Resumo automático (IA local indisponível):\n\n"
        + "\n".join(blocos)
        + "\n\nInicie o servidor de IA local (ex.: Ollama) e configure LOCAL_AI_MODEL no .env."
    )


def _fallback_local_ai_falhou(blocos: list[str], motivo: str) -> str:
    dica = (
        "A IA local não devolveu texto utilizável "
        f"({motivo}). Confira se o servidor local está ativo (LOCAL_AI_BASE_URL/LOCAL_AI_CHAT_URL) "
        "e se o modelo está instalado. Modelo atual: " + _modelo_local() + "."
    )
    return "Resumo automático (IA indisponível nesta tentativa):\n\n" + "\n".join(blocos) + "\n\n" + dica


async def _chat_local(system: str, user: str) -> tuple[Optional[str], str]:
    """Devolve (texto, motivo). motivo == 'ok' em sucesso."""
    try:
        max_tok = min(
            3200,
            max(256, int(os.environ.get("HUB_CONSISTENCIA_LOCAL_MAX_TOKENS", "2200"))),
        )
    except (TypeError, ValueError):
        max_tok = 2200
    return await lai.chat_messages(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.25,
        max_tokens=max_tok,
    )


async def analisar_consistencia_resultados_historico() -> dict[str, Any]:
    """
    Gera texto em português (IA) sobre coerência dos dados por segmento.
    """
    lim = max(40, min(int(os.environ.get("HUB_CONSISTENCIA_LIMITE_LINHAS", "100")), 200))
    blocos: list[str] = []
    for tipo in ("rua", "rodovia", "bitcoin"):
        blocos.append(await _resumo_tipo(tipo, limite=lim))

    dados_brutos = "\n\n".join(blocos)
    system = (
        "Você é um auditor de dados do hub Previsao.io / Palpita (SQLite local + watcher em Python). "
        "NÃO é um pipeline de «treino» clássico de ML: as previsões combinam heurísticas, histórico, "
        "IA local (servidor próprio) e variáveis de ambiente (ex.: blend RUA_BLEND_*). "
        "Os dados vêm da API pública Palpita e são gravados por um watcher; faltas de valueFinal/contagem "
        "costumam ser atraso de API ou necessidade de backfill — não confundir com «hiperparâmetros de treino».\n\n"
        "Regras de estilo:\n"
        "- Português do Brasil, técnico e direto.\n"
        "- Não repitas a mesma frase de conclusão em cada segmento; varia o vocabulário.\n"
        "- Não cries números ou percentagens que não estejam nos dados fornecidos.\n"
        "- Se a taxa CERTO/(CERTO+ERRADO) estiver perto de 50% com n pequeno, não cries alarme — contextualiza.\n"
        "- Distingue: (A) lacunas de coleta/gravação SQLite vs (B) desempenho da previsão (CERTO/ERRADO).\n"
        "- Sugestões práticas: referir quando fizer sentido watcher Palpita (PALPITA_*), reinício do serviço, "
        "verificação de .env para IA, ou revisão de regras no código — evita sugestões vagas de «ajustar treino».\n\n"
        "Estrutura obrigatória: ## Rua, ## Rodovia, ## Bitcoin, ## Conclusão (parágrafo único)."
    )
    user = (
        "Com base apenas nos blocos abaixo, resume riscos de consistência por segmento e 1–3 ações concretas "
        "quando houver problema real (ex.: muitas linhas sem marcação = possível falha de gravação ou mercados "
        "sem análise ao abrir; muitos nulos em valueFinal/contagem = reforçar watcher/backfill).\n\n"
        f"{dados_brutos}"
    )

    texto, motivo = await _chat_local(system, user)
    fonte: Optional[str] = "ia_local" if texto else None

    if not texto:
        fonte = "heuristica_sem_ia"
        if motivo in {"local_ai_desligada", "mensagens_vazias"}:
            texto = _fallback_sem_local_ai(blocos)
        else:
            texto = _fallback_local_ai_falhou(blocos, motivo)

    out: dict[str, Any] = {
        "ok": True,
        "analise_pt": texto,
        "fonte": fonte,
        "limite_linhas_por_tipo": lim,
        "local_ai_habilitada": lai.local_ai_habilitada(),
    }
    if texto and fonte == "ia_local":
        out["ia_motivo"] = "ok"
    elif not fonte or fonte == "heuristica_sem_ia":
        out["ia_motivo"] = motivo
    return out
