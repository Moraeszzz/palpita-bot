"""
utils/formatters.py — Funções de formatação para mensagens Telegram e logs.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo


def fmt_brl(value: float) -> str:
    """Formata valor em BRL com sinal."""
    sign = "+" if value >= 0 else ""
    return f"R$ {sign}{value:.4f}"


def fmt_pct(value: float) -> str:
    """Formata percentual."""
    return f"{value:.2f}%"


def fmt_ts(ts_str: str) -> str:
    """Formata timestamp ISO no fuso do Brasil (BRT)."""
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        try:
            br_tz = ZoneInfo("America/Sao_Paulo")
        except Exception:
            br_tz = timezone(timedelta(hours=-3))
        dt_brt = dt.astimezone(br_tz)
        return dt_brt.strftime("%d/%m %H:%M BRT")
    except Exception:
        return ts_str[:16] if ts_str else "—"


def fmt_score(score: float) -> str:
    """Formata score com emoji de cor."""
    if score >= 80:
        return f"🟢 {score:.0f}"
    elif score >= 65:
        return f"🟡 {score:.0f}"
    else:
        return f"🔴 {score:.0f}"


def fmt_resultado(resultado: Optional[str], lucro: Optional[float]) -> str:
    """Formata resultado de operação."""
    if resultado is None:
        return "⏳ aberta"
    if resultado == "WIN":
        return f"✅ WIN {fmt_brl(lucro or 0)}"
    if resultado == "LOSS":
        return f"❌ LOSS {fmt_brl(lucro or 0)}"
    return f"⚪ {resultado}"


def fmt_decisao(decisao: str) -> str:
    """Formata decisão de compra/venda."""
    return "🟢 COMPRA" if decisao == "BUY" else "🔴 VENDA"


def fmt_tipo(tipo: str) -> str:
    """Formata tipo de evento com emoji."""
    emojis = {"rodovia": "🚗", "rua": "🚶", "bitcoin": "₿"}
    return f"{emojis.get(tipo, '📊')} {tipo.upper()}"


def fmt_status_report(stats: dict, config: dict, pesos: dict, ops_hoje: int) -> str:
    """Monta relatório de status completo."""
    taxa = stats.get("taxa_acerto", 0)
    taxa_emoji = "🟢" if taxa >= 65 else ("🟡" if taxa >= 50 else "🔴")

    pct_banca = config.get("pct_banca_por_operacao", 2.5)
    tipos = config.get("tipos_habilitados", ["rodovia", "rua", "bitcoin"])

    pesos_fmt = "\n".join(
        f"  `{k}`: `{v:.3f}`"
        for k, v in sorted(pesos.items(), key=lambda x: -x[1])
    )

    return (
        f"📊 *Desempenho*\n"
        f"  Total operações: `{stats.get('total', 0)}`\n"
        f"  Wins / Losses: `{stats.get('wins', 0)}` / `{stats.get('losses', 0)}`\n"
        f"  {taxa_emoji} Taxa de acerto: `{taxa}%`\n"
        f"  Lucro total: `{fmt_brl(stats.get('lucro_total', 0))}`\n"
        f"  Drawdown máx: `{fmt_brl(stats.get('max_drawdown', 0))}`\n"
        f"  Lucro médio/op: `{fmt_brl(stats.get('lucro_medio', 0))}`\n\n"
        f"⚙️ *Configurações*\n"
        f"  Escolha da perna: *sempre a de maior score* (sem limiar mínimo)\n"
        f"  Aposta: `{pct_banca}%` do saldo BRL atual (lido na API a cada ordem)\n"
        f"  Operações hoje: `{ops_hoje}`\n"
        f"  Tipos: `{', '.join(tipos)}`\n\n"
        f"🧠 *Pesos das Estratégias*\n{pesos_fmt}"
    )


def fmt_backtest_report(result: dict) -> str:
    """Monta relatório de backtest."""
    if "erro" in result:
        return f"❌ Erro: {result['erro']}"

    total = result["total_operacoes"]
    taxa = result["taxa_acerto"]
    taxa_emoji = "🟢" if taxa >= 65 else ("🟡" if taxa >= 50 else "🔴")

    lines = [
        "📊 *Resultado do Backtest (30 dias)*\n",
        f"🎯 Score mínimo usado: `{result['score_minimo_usado']}`",
        f"📈 Total operações simuladas: `{total}`",
        f"✅ Wins: `{result['wins']}`  |  ❌ Losses: `{result['losses']}`",
        f"{taxa_emoji} Taxa de acerto: `{taxa}%`",
        f"💰 Lucro simulado total: `{fmt_brl(result['lucro_total'])}`",
        f"📉 Drawdown máximo: `{fmt_brl(result['drawdown_maximo'])}`",
    ]

    if result.get("mensagem"):
        lines.append(f"\n_ℹ️ {result['mensagem']}_")

    # Mostra até 5 exemplos
    sample = result.get("sample_ops", [])[:5]
    if sample:
        lines.append("\n*Amostra de operações:*")
        for op in sample:
            emoji = "✅" if op["resultado"] == "WIN" else "❌"
            lines.append(
                f"{emoji} {fmt_tipo(op['tipo'])} | {op['decisao']} "
                f"| {op['preco_entrada']:.2f}→{op['preco_saida']:.2f} "
                f"| {fmt_brl(op['lucro'])}"
            )

    return "\n".join(lines)
