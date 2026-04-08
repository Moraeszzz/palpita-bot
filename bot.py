"""
bot.py — Bot Telegram com todos os comandos obrigatórios.
Usa python-telegram-bot v20+ (async); v22+ recomendado no Python 3.13.

Jobs legados (varredura automática de ordens + coletor de preços no processo do bot)
ficam DESLIGADOS por padrão. Para reativar o modelo antigo de trading automático:
  ENABLE_LEGACY_BOT_JOBS=1
"""

import asyncio
import logging
import os
import json
from datetime import datetime, timezone

from telegram import BotCommand, Update
from telegram.error import NetworkError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    CallbackContext,
)
from telegram.constants import ParseMode

import database as db
from security import encrypt, decrypt
from api_client import PrevisaoClient
import trading_engine as te
import backtest as bt
import learning_engine as le
import simulator as sim
from utils.formatters import fmt_status_report, fmt_backtest_report, fmt_resultado, fmt_tipo, fmt_ts
from utils.validators import validate_api_key, validate_secret_key, validate_config_value

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# ESTADO GLOBAL (por usuário)
# ─────────────────────────────────────────────────────────────────────────────
_stats_hoje: dict[int, dict] = {}   # telegram_id → {count: int}


def _stats(telegram_id: int) -> dict:
    if telegram_id not in _stats_hoje:
        _stats_hoje[telegram_id] = {"count": 0}
    return _stats_hoje[telegram_id]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

async def _reply(update: Update, text: str) -> None:
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


def _fmt_bool(v) -> str:
    return "✅ Sim" if v else "❌ Não"


# ─────────────────────────────────────────────────────────────────────────────
# /start
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    await db.upsert_usuario(tg.id, tg.username)
    msg = (
        "🤖 *PALPITA BOT*\n\n"
        "Bem-vindo ao sistema de trading automatizado com aprendizado contínuo!\n\n"
        "*Comandos disponíveis:*\n"
        "• `/cadastrar pk_xxx sk_yyy` — *obrigatório*: suas chaves da Previsao.io para ler saldo/conta e operar\n"
        "• `/ligar` — inicia operação automática\n"
        "• `/desligar` — para operação automática\n"
        "• `/status` — exibe status atual\n"
        "• `/historico` — mostra últimas operações\n"
        "• `/config` — score, `%` da banca por aposta, tipos…\n"
        "• `/backtest` — roda simulação histórica\n\n"
        "_Taxa zero em todas as ordens via API._"
    )
    await _reply(update, msg)


# ─────────────────────────────────────────────────────────────────────────────
# /cadastrar
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_cadastrar(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    args = ctx.args

    if len(args) != 2:
        await _reply(update, "⚠️ Uso: `/cadastrar pk_xxx sk_yyy`")
        return

    api_key, secret_key = args[0], args[1]

    # Valida formato
    ok1, err1 = validate_api_key(api_key)
    ok2, err2 = validate_secret_key(secret_key)
    if not ok1:
        await _reply(update, f"⚠️ API Key inválida: {err1}")
        return
    if not ok2:
        await _reply(update, f"⚠️ Secret Key inválida: {err2}")
        return

    # Testa conectividade
    client = PrevisaoClient(api_key, secret_key)
    balance = await client.get_balance()
    await client.close()

    if balance is None:
        await _reply(update, "❌ Credenciais inválidas ou API indisponível. Verifique suas chaves.")
        return

    # Encripta e salva
    uid = await db.upsert_usuario(tg.id, tg.username)
    await db.salvar_credenciais(tg.id, encrypt(api_key), encrypt(secret_key))

    saldo_brl = 0.0
    for b in balance:
        if b.get("currency") == "BRL":
            saldo_brl = float(b.get("amount", 0))

    await _reply(
        update,
        f"✅ Chaves cadastradas com sucesso!\n"
        f"💰 Saldo BRL: R$ {saldo_brl:.2f}\n\n"
        f"Use `/ligar` para iniciar o bot."
    )

    # Deleta mensagem com as chaves (privacidade)
    try:
        await update.message.delete()
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# /ligar
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_ligar(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    usuario = await db.get_usuario(tg.id)

    if not usuario or not usuario.get("api_key_enc"):
        await _reply(update, "⚠️ Use `/cadastrar` primeiro para registrar suas chaves.")
        return

    await db.set_ativo(tg.id, True)
    _stats(tg.id)["count"] = 0
    await _reply(
        update,
        "✅ *Bot ligado!* Agora operando automaticamente.\n"
        "O sistema analisa mercados a cada 5 minutos.\n"
        "Use `/status` para acompanhar."
    )


# ─────────────────────────────────────────────────────────────────────────────
# /desligar
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_desligar(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    await db.set_ativo(tg.id, False)
    await _reply(update, "🛑 Bot desligado. Ordens existentes permanecem abertas.")


# ─────────────────────────────────────────────────────────────────────────────
# /status
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    usuario = await db.get_usuario(tg.id)

    if not usuario:
        await _reply(update, "⚠️ Usuário não encontrado. Use `/start`.")
        return

    stats = await db.stats_operacoes(usuario["id"])
    ativo = bool(usuario.get("ativo"))
    tem_chaves = bool(usuario.get("api_key_enc"))

    pesos = await db.get_pesos()
    ops_hoje = _stats(tg.id).get("count", 0)
    config = await db.get_config(tg.id)
    cfg_merged = {**te.DEFAULT_CONFIG, **config}

    from market_collector import COLLECTOR_INTERVAL_SEC, get_stats

    cs = get_stats()
    header = (
        f"🔌 Ativo: {'✅ Sim' if ativo else '❌ Não'}\n"
        f"🔑 Chaves: {'✅ Cadastradas' if tem_chaves else '❌ Não cadastradas'}\n"
        f"📡 Coleta de mercado: a cada {COLLECTOR_INTERVAL_SEC}s "
        f"({cs.get('ticks', 0)} ciclos, último +{cs.get('ultimo_inserted', 0)} preços)\n\n"
    )
    body = fmt_status_report(stats, cfg_merged, pesos, ops_hoje)
    await _reply(update, header + body)


# ─────────────────────────────────────────────────────────────────────────────
# /historico
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_historico(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    usuario = await db.get_usuario(tg.id)
    if not usuario:
        await _reply(update, "⚠️ Use `/start` primeiro.")
        return

    ops = await db.listar_operacoes(usuario["id"], limite=10)
    if not ops:
        await _reply(update, "📭 Nenhuma operação registrada ainda.")
        return

    linhas = ["📋 *Últimas 10 operações:*\n"]
    for op in ops:
        linhas.append(
            f"{fmt_tipo(op['evento'])} | {op['decisao']} "
            f"| score={op['score']:.0f} | {fmt_resultado(op.get('resultado'), op.get('lucro'))}"
            f"\n  `{fmt_ts(op.get('criado_em',''))}`"
        )

    await _reply(update, "\n".join(linhas))


# ─────────────────────────────────────────────────────────────────────────────
# /config
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_config(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    tg = update.effective_user
    args = ctx.args
    config = await db.get_config(tg.id)

    if not args:
        # Exibe configuração atual
        cfg_merged = {**te.DEFAULT_CONFIG, **config}
        linhas = ["⚙️ *Configurações atuais:*\n"]
        for k, v in cfg_merged.items():
            linhas.append(f"  `{k}` = `{v}`")
        linhas.append("\nPara alterar: `/config chave valor`")
        linhas.append("Ex: `/config pct_banca_por_operacao 2.5`")
        await _reply(update, "\n".join(linhas))
        return

    if len(args) < 2:
        await _reply(update, "⚠️ Uso: `/config chave valor`")
        return

    chave, valor_str = args[0], args[1]
    chaves_validas = set(te.DEFAULT_CONFIG.keys())

    if chave not in chaves_validas:
        await _reply(update, f"⚠️ Chave inválida. Válidas: `{'`, `'.join(sorted(chaves_validas))}`")
        return

    ok, valor, err = validate_config_value(chave, valor_str)
    if not ok:
        await _reply(update, f"⚠️ {err}")
        return

    config[chave] = valor
    await db.set_config(tg.id, config)
    await _reply(update, f"✅ Configuração atualizada: `{chave}` = `{valor}`")


# ─────────────────────────────────────────────────────────────────────────────
# /backtest
# ─────────────────────────────────────────────────────────────────────────────

async def cmd_backtest(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    args = ctx.args
    tipo_filtro = args[0] if args else None
    score_min = float(args[1]) if len(args) > 1 else 65.0

    await _reply(update, "⏳ Rodando backtest nos últimos 30 dias... aguarde.")

    result = await bt.run_backtest(tipo_evento=tipo_filtro, score_minimo=score_min)

    await _reply(update, fmt_backtest_report(result))


# ─────────────────────────────────────────────────────────────────────────────
# JOB: varredura automática (mercados + ordens) — padrão 5s (SCAN_INTERVAL_SEC)
# ─────────────────────────────────────────────────────────────────────────────

async def job_ciclo_automatico(ctx: CallbackContext) -> None:
    """Executa para todos os usuários ativos."""
    usuarios = await db.listar_usuarios_ativos()
    if not usuarios:
        return

    logger.info(f"Ciclo automático: {len(usuarios)} usuário(s) ativo(s).")

    for usuario in usuarios:
        tg_id = usuario["telegram_id"]
        try:
            ops = await te.run_ciclo_usuario(usuario, _stats(tg_id))
            if ops:
                linhas = [f"🤖 *{len(ops)} nova(s) ordem(ns) executada(s):*"]
                for op in ops:
                    linhas.append(
                        f"• {op['decisao']} {op['tipo'].upper()} "
                        f"| preço={op['preco']:.2f} | score={op['score']:.0f}"
                    )
                await ctx.bot.send_message(
                    chat_id=tg_id,
                    text="\n".join(linhas),
                    parse_mode=ParseMode.MARKDOWN,
                )
        except Exception as e:
            logger.error(f"Erro no ciclo para user {tg_id}: {e}", exc_info=True)


async def job_verificar_posicoes(ctx: CallbackContext) -> None:
    """Verifica posições resolvidas a cada 15 min."""
    usuarios = await db.listar_usuarios_ativos()
    for usuario in usuarios:
        tg_id = usuario["telegram_id"]
        try:
            resolvidas = await te.verificar_posicoes_abertas(usuario)
            for op in resolvidas:
                emoji = "✅" if op["resultado"] == "WIN" else "❌"
                await ctx.bot.send_message(
                    chat_id=tg_id,
                    text=(
                        f"{emoji} *Operação resolvida!*\n"
                        f"Tipo: {op['evento'].upper()} | {op['decisao']}\n"
                        f"Resultado: *{op['resultado']}*\n"
                        f"Lucro: `R$ {op['lucro']:+.4f}`"
                    ),
                    parse_mode=ParseMode.MARKDOWN,
                )
        except Exception as e:
            logger.error(f"Erro ao verificar posições para {tg_id}: {e}", exc_info=True)


async def job_purgar_historico(ctx: CallbackContext) -> None:
    """Purga eventos antigos (>30 dias) uma vez por dia."""
    removed = await db.purgar_eventos_antigos()
    if removed > 0:
        logger.info(f"Purga diária: {removed} eventos removidos.")


SCAN_INTERVAL_SEC = int(os.environ.get("SCAN_INTERVAL_SEC", "5"))
COLLECTOR_INTERVAL = int(os.environ.get("COLLECTOR_INTERVAL_SEC", "5"))


async def job_coletar_mercado_global(ctx: CallbackContext) -> None:
    """
    Coleta contínua: preços reais → historico_eventos + features (sem ordens).
    Desligar: DISABLE_MARKET_COLLECTOR=1
    """
    if os.environ.get("DISABLE_MARKET_COLLECTOR", "").lower() in ("1", "true", "yes"):
        return
    try:
        from market_collector import run_collection_tick

        r = await run_collection_tick()
        if r.get("ok") and r.get("inserted", 0) > 0:
            logger.debug(
                "Coletor global: +%s preços em %s mercados.",
                r["inserted"],
                r["mercados"],
            )
        elif not r.get("ok") and r.get("erro"):
            logger.warning("Coletor global: %s", r["erro"])
    except Exception:
        logger.exception("job_coletar_mercado_global")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

async def post_init(app: Application) -> None:
    """Inicializa banco, popula dados sintéticos se necessário."""
    os.makedirs("data", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    await db.init_db()
    await sim.popular_se_vazio()
    logger.info("Bot inicializado.")


async def error_handler(_update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Evita traceback completo em falhas de rede transitórias do Telegram (getUpdates)."""
    err = context.error
    if isinstance(err, NetworkError):
        logger.warning("Telegram rede transitória (tentará de novo): %s", err)
        return
    logger.exception("Erro não tratado no handler Telegram", exc_info=err)


def main() -> None:
    token = os.environ.get("BOT_TOKEN")
    if not token:
        raise ValueError("Variável de ambiente BOT_TOKEN não definida.")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/bot.log", encoding="utf-8"),
        ],
    )

    app = (
        Application.builder()
        .token(token)
        .post_init(post_init)
        .build()
    )
    app.add_error_handler(error_handler)

    # Registra comandos
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("cadastrar", cmd_cadastrar))
    app.add_handler(CommandHandler("ligar", cmd_ligar))
    app.add_handler(CommandHandler("desligar", cmd_desligar))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("historico", cmd_historico))
    app.add_handler(CommandHandler("config", cmd_config))
    app.add_handler(CommandHandler("backtest", cmd_backtest))

    # Jobs periódicos
    jq = app.job_queue
    legacy = os.environ.get("ENABLE_LEGACY_BOT_JOBS", "").lower() in ("1", "true", "yes")
    if legacy:
        jq.run_repeating(
            job_ciclo_automatico,
            interval=SCAN_INTERVAL_SEC,
            first=max(2, min(SCAN_INTERVAL_SEC, 15)),
        )
        jq.run_repeating(job_verificar_posicoes, interval=900, first=60)
        jq.run_repeating(
            job_coletar_mercado_global,
            interval=COLLECTOR_INTERVAL,
            first=12,
        )
        logger.info(
            "Jobs legado ATIVOS: ciclo automático a cada %ss; coletor a cada %ss; posições a cada 15 min.",
            SCAN_INTERVAL_SEC,
            COLLECTOR_INTERVAL,
        )
    else:
        logger.info(
            "Jobs legado DESLIGADOS (sem varredura de ordens nem coletor neste processo). "
            "Defina ENABLE_LEGACY_BOT_JOBS=1 para o comportamento antigo. "
            "Hub Palpita / resultados usam o dashboard ou o watcher dedicado."
        )
    jq.run_repeating(job_purgar_historico, interval=86400, first=3600)  # 1x por dia
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
