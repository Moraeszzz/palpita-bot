"""
config.py — Valores padrão de ambiente centralizados.

Carregue na inicialização (run_bot, dashboard, testes) com `load_config()`.
O arquivo `.env` continua servindo para segredos e sobrescritas; chaves ausentes
recebem os valores abaixo via os.environ.setdefault.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Union

# Raiz do repositório (pasta que contém este arquivo)
ROOT = Path(__file__).resolve().parent


# ── Simulação — laboratório offline (`simulation_lab.py`)
# O laboratório só deve sugerir ou correlacionar alterações que possam ser feitas
# via variáveis listadas em ENV_DEFAULTS (overrides no `.env`). Não usar «margens»
# ou hiperparâmetros inventados que não existam como chave configurável.
#
# Chaves espelhadas pelo simulador (cenários contrafactuais sobre payloads já gravados):
#   Rua:     RUA_INVERT
#   Bitcoin: BITCOIN_INVERTER_SINAL, BITCOIN_NEUTRAL_MARGIN (abstém no lab se |P−0,5| < margem)
#   Rodovia: RODOVIA_INVERTER_PARAMETROS, RODOVIA_PESO_TAXA_REGIME, RODOVIA_REGIME_MIN_AMOSTRAS,
#            RODOVIA_REGIME_PICO_MANHA_INI/FIM, PICO_TARDE_INI/FIM, MORTO_INI/FIM (presets de janela)
#
# Parâmetros de ENV que influenciam o motor em produção mas NÃO são re-simulados no lab
# (ex.: RUA_BLEND_*, HUB_DROPOUT_*) não aparecem na grelha — seria necessário reexecutar a IA.

SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS: tuple[float, ...] = (0.0, 0.01, 0.015, 0.02, 0.03)

# Varredura «indicador a indicador» no laboratório (um parâmetro de cada vez; valores em `simulacao_lab_valores_candidatos_chave`).
# Só inclui chaves cujo efeito pode ser re-simulado offline (ver `rua_lab_param` / `simulation_lab`).
# Modelo Rua: filtro FR (extremos + encolher meio-termo) quando `fluxo_relativo` existe no payload gravado.
SIMULACAO_LAB_RUA_CHAVES_INDICADORES: tuple[str, ...] = (
    "RUA_FR_EXTREMO_ALTO",
    "RUA_FR_EXTREMO_BAIXO",
    "RUA_FR_MEIO_TERMO_ENCOLHER",
    "RUA_INDICADORES_FORCA",
)
SIMULACAO_LAB_RODOVIA_CHAVES_INDICADORES: tuple[str, ...] = (
    "RODOVIA_MARGE_LIMIAR_EXTREMO",
)
SIMULACAO_LAB_BITCOIN_CHAVES_INDICADORES: tuple[str, ...] = ("BITCOIN_NEUTRAL_MARGIN",)


def _simulacao_lab_clamp_candidato(chave: str, v: float) -> float:
    """Limites alinhados a `rua_lab_param` / rodovia."""
    ch = (chave or "").strip().upper()
    if ch == "RUA_FR_EXTREMO_ALTO":
        return max(1.0, min(1.35, v))
    if ch == "RUA_FR_EXTREMO_BAIXO":
        return max(0.65, min(1.0, v))
    if ch == "RUA_FR_MEIO_TERMO_ENCOLHER":
        return max(0.0, min(1.0, v))
    if ch == "RUA_INDICADORES_FORCA":
        return max(0.0, min(0.35, v))
    if ch == "RODOVIA_MARGE_LIMIAR_EXTREMO":
        return max(0.0, min(0.12, v))
    return v


def simulacao_lab_valores_candidatos_chave(chave: str) -> list[str]:
    """
    Valores string (ENV) para testar **um** indicador de cada vez no laboratório.
    Usa multiplicadores em torno do default em `ENV_DEFAULTS` para chaves numéricas.
    """
    ch = (chave or "").strip().upper()
    if ch == "RODOVIA_MARGE_LIMIAR_EXTREMO":
        return ["0.008", "0.012", "0.015", "0.022", "0.03", "0.045", "0.06"]
    if ch == "BITCOIN_NEUTRAL_MARGIN":
        return [str(x) for x in SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS]
    if ch == "RUA_FR_EXTREMO_ALTO":
        return ["1.0", "1.05", "1.1", "1.12", "1.16", "1.2", "1.25", "1.3"]
    if ch == "RUA_FR_EXTREMO_BAIXO":
        return ["0.7", "0.75", "0.8", "0.84", "0.88", "0.92", "0.96", "1.0"]
    if ch == "RUA_FR_MEIO_TERMO_ENCOLHER":
        return ["0.0", "0.2", "0.35", "0.5", "0.65", "0.8", "1.0"]
    if ch == "RUA_INDICADORES_FORCA":
        return ["0.0", "0.06", "0.08", "0.12", "0.16", "0.2", "0.25", "0.3"]
    raw = ENV_DEFAULTS.get(ch, "0")
    try:
        base = float(str(raw).replace(",", "."))
    except (TypeError, ValueError):
        base = 0.05
    out: list[str] = []
    for m in (0.80, 0.90, 1.0, 1.10, 1.20):
        vv = _simulacao_lab_clamp_candidato(ch, base * m)
        s = f"{vv:.6g}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        out.append(s)
    # garantir o default explícito
    bd = _simulacao_lab_clamp_candidato(ch, base)
    bds = f"{bd:.6g}"
    if "." in bds:
        bds = bds.rstrip("0").rstrip(".")
    if bds not in out:
        out.append(bds)
    # únicos, ordenados numericamente
    uniq: dict[float, str] = {}
    for x in out:
        try:
            uniq[float(str(x).replace(",", "."))] = str(x)
        except (TypeError, ValueError):
            continue
    return [uniq[k] for k in sorted(uniq.keys())]


def simulacao_lab_documentacao_parametros() -> dict[str, Any]:
    """Metadados para o hub / relatório IA: só chaves realmente testáveis via config."""
    return {
        "nota": (
            "Sugestões do laboratório devem usar apenas chaves presentes em ENV_DEFAULTS / .env. "
            "Grelhas abaixo são os valores candidatos usados em simulation_lab."
        ),
        "rua": {
            "chaves": ["RUA_INVERT"],
            "grelha": {"RUA_INVERT": ["0", "1"]},
            "varredura_indicador_a_indicador": list(SIMULACAO_LAB_RUA_CHAVES_INDICADORES),
        },
        "bitcoin": {
            "chaves": ["BITCOIN_INVERTER_SINAL", "BITCOIN_NEUTRAL_MARGIN"],
            "grelha": {
                "BITCOIN_INVERTER_SINAL": ["0", "1"],
                "BITCOIN_NEUTRAL_MARGIN": [str(x) for x in SIMULACAO_LAB_BITCOIN_MARGEM_CANDIDATOS],
            },
            "varredura_indicador_a_indicador": list(SIMULACAO_LAB_BITCOIN_CHAVES_INDICADORES),
        },
        "rodovia": {
            "chaves": ["RODOVIA_INVERTER_PARAMETROS", "RODOVIA_MARGE_LIMIAR_EXTREMO"],
            "grelha": {
                "RODOVIA_INVERTER_PARAMETROS": ["0", "1"],
                "RODOVIA_MARGE_LIMIAR_EXTREMO": [
                    "0.008",
                    "0.012",
                    "0.015",
                    "0.022",
                    "0.03",
                    "0.045",
                    "0.06",
                ],
            },
            "varredura_indicador_a_indicador": list(SIMULACAO_LAB_RODOVIA_CHAVES_INDICADORES),
        },
    }


# Chaves com valor por omissão (não incluir segredos: BOT_TOKEN, *API_KEY*, *SECRET*)
ENV_DEFAULTS: dict[str, str] = {
    # App / dashboard
    "LOG_LEVEL": "INFO",
    "DASHBOARD_HOST": "0.0.0.0",
    "DASHBOARD_PORT": "8080",
    # Palpita / mercados
    "PALPITA_PUBLIC_API_BASE": "https://app.palpita.io/api/v1",
    "ALLOWED_MARKET_IDS": "27492,27493,27494",
    "BLOCKED_MARKET_IDS": "",
    "MARKET_ID_EVENT_TYPES": "27492:rodovia,27493:bitcoin,27494:rua",
    # Intervalos
    "SCAN_INTERVAL_SEC": "5",
    "COLLECTOR_INTERVAL_SEC": "5",
    "AUTO_TRADE_INTERVAL_SEC": "5",
    "LIVE_SIM_INTERVAL_SEC": "5",
    # IA local (servidor proprio), sem API de terceiros
    "LOCAL_AI_ENABLED": "1",
    "LOCAL_AI_BASE_URL": "http://127.0.0.1:11434",
    "LOCAL_AI_CHAT_URL": "http://127.0.0.1:11434/api/chat",
    "LOCAL_AI_MODEL": "qwen2.5:7b-instruct",
    "LOCAL_AI_TIMEOUT_SEC": "180",
    "LOCAL_AI_TOP_P": "0.88",
    "LOCAL_AI_TOP_K": "40",
    "LOCAL_AI_REPETITION_PENALTY": "1.15",
    "LOCAL_AI_AUTO_START": "1",
    "LOCAL_AI_START_COMMAND": "ollama serve",
    "LOCAL_AI_START_WAIT_SEC": "25",
    # Hub
    "HUB_CONSISTENCIA_LIMITE_LINHAS": "100",
    "HUB_CONSISTENCIA_LOCAL_MAX_TOKENS": "2200",
    "HUB_DROPOUT_MIN_TRADES": "50",
    "HUB_DROPOUT_ERRO_LIMIAR": "0.45",
    "HUB_DROPOUT_PESO_MULT": "0.55",
    "HUB_DROPOUT_PESO_MIN": "0.12",
    "HUB_DROPOUT_CONVICTION_MULT": "0.55",
    # Motor de aprendizagem (score + grupos)
    "LEARNING_SCORE_MIN": "65",
    "LEARNING_FAIXA_MIN": "10",
    "LEARNING_GRUPO_MIN_SAMPLES": "3",
    "LEARNING_GRUPO_FATOR_MIN": "0.75",
    "LEARNING_GRUPO_FATOR_MAX": "1.25",
    # Rua
    "RUA_INVERT": "0",
    "RUA_PROB_CACHE_TTL_SEC": "120",
    # Timeout total (s) para IA local ao calcular probabilidade Rua (evita 15s da API Palpita)
    "RUA_IA_HTTP_TIMEOUT_SEC": "120",
    "RUA_FR_EXTREMO_ALTO": "1.12",
    "RUA_FR_EXTREMO_BAIXO": "0.88",
    "RUA_FR_MEIO_TERMO_ENCOLHER": "0.50",
    "RUA_INDICADORES_ATIVOS": "1",
    "RUA_INDICADORES_FORCA": "0.12",
    "RUA_BLEND_PESO_HISTORICO_BASE": "0.40",
    "RUA_BLEND_PESO_HISTORICO_POR_AMOSTRA": "0.006",
    "RUA_BLEND_PESO_HISTORICO_MAX": "0.55",
    # Pesos dos indicadores técnicos (soma ~1.0)
    "RUA_IND_PESO_STREAK": "0.25",      # Sequências consecutivas (MAIS IMPORTANTE)
    "RUA_IND_PESO_ZSCORE": "0.20",      # Detecção de outliers
    "RUA_IND_PESO_RSI": "0.15",         # Índice de força relativa
    "RUA_IND_PESO_MEDIAS": "0.12",      # Médias móveis
    "RUA_IND_PESO_BOLLINGER": "0.10",   # Bandas de Bollinger
    "RUA_IND_PESO_MOMENTUM": "0.08",    # Momentum/aceleração
    "RUA_IND_PESO_DURACAO": "0.05",     # Correlação com duração
    "RUA_IND_PESO_TAXA_NORM": "0.05",   # Taxa normalizada
    # Gerador de sinais
    "SIGNAL_CONFIANCA_MINIMA": "40",    # Confiança mínima para emitir sinal (0-100)
    "SIGNAL_HISTORICO_LIMITE": "80",    # Eventos passados a analisar
    # Bitcoin
    "BITCOIN_INVERTER_SINAL": "0",
    "BITCOIN_NEUTRAL_MARGIN": "0.015",
    # Rodovia
    "RODOVIA_INVERTER_PARAMETROS": "0",
    "RODOVIA_REGIME_TZ": "America/Sao_Paulo",
    "RODOVIA_REGIME_PICO_MANHA_INI": "6",
    "RODOVIA_REGIME_PICO_MANHA_FIM": "9",
    "RODOVIA_REGIME_PICO_TARDE_INI": "17",
    "RODOVIA_REGIME_PICO_TARDE_FIM": "20",
    "RODOVIA_REGIME_MORTO_INI": "23",
    "RODOVIA_REGIME_MORTO_FIM": "6",
    "MARGE_CONFIDENCE": "0.06",
    "RODOVIA_MARGE_LIMIAR_EXTREMO": "0.015",
    "RODOVIA_CONFIANCA_ALTA_MIN": "0.14",
    # Palpita live / resultados
    "AUTO_LIVE_SIM": "1",
    "PALPITA_LIVE_SCRAPE": "1",
    "PALPITA_SNAPSHOT_SCRAPE": "1",
    "PALPITA_SNAPSHOT_SCRAPE_RETRIES": "2",
    "PALPITA_LIVE_PAGE_BASES": "https://app.palpita.io,https://app.previsao.io",
    "PALPITA_VALUEFINAL_API_ATTEMPTS": "10",
    "PALPITA_VALUEFINAL_API_DELAY_SEC": "2.5",
    "PALPITA_VALUEFINAL_SCRAPE_ROUNDS": "5",
    "PALPITA_VALUEFINAL_SCRAPE_DELAY_SEC": "3.5",
    "PALPITA_VALUEFINAL_SCRAPE_ROUNDS_BITCOIN": "9",
    "PALPITA_VALUEFINAL_SCRAPE_DELAY_BITCOIN_SEC": "4.0",
    "PALPITA_VALUEFINAL_PRE_INSERT_API_ATTEMPTS": "2",
    "PALPITA_VALUEFINAL_PRE_INSERT_DELAY_SEC": "0.75",
    "PALPITA_VALUEFINAL_BACKFILL": "1",
    "PALPITA_VALUEFINAL_BACKFILL_LIMITE": "18",
    "PALPITA_RESULTADOS_INTERVAL_SEC": "4",
    "PALPITA_RESULTADOS_ID_SCAN_MAX": "55",
    "PALPITA_LABELS_BACKFILL_LIMITE": "18",
    "PALPITA_REPARA_COLETA_LIMITE": "15",
    "PALPITA_REPARA_ACERTOS_LIMITE": "24",
    "PALPITA_REPARA_RUA_ENTRADA_LIMITE": "12",
    "PALPITA_POS_RESOLVE_SCRAPE_DELAY_SEC": "2.0",
    "PALPITA_RESULTADOS_FOLLOWUP_SEC": "1.0",
    # Vídeo / Oracore (base HTTPS; override em .env se o teu stream for outro host)
    "PALPITA_ANALYZER_NO_BROWSER": "1",
    "ORACORE_COUNT_BASE": "https://streaming3.oracore.tech",
    "ORACORE_RECT_MIN_AREA": "120",
    "ORACORE_RECT_MIN_SIDE": "10",
    "ORACORE_COUNT_TIMEOUT_SEC": "12",
}


def simulacao_lab_rodoovia_janelas_presets() -> list[tuple[str, tuple[int, int, int, int, int, int]]]:
    """
    Presets de janelas horárias (pico manhã, pico tarde, morto) alinhados a ENV_DEFAULTS
    mais variações que o usuário pode copiar para as chaves RODOVIA_REGIME_*.
    Ordem: PICO_M_INI, PICO_M_FIM, PICO_T_INI, PICO_T_FIM, MORTO_INI, MORTO_FIM.
    """
    d = ENV_DEFAULTS
    cur = (
        int(d["RODOVIA_REGIME_PICO_MANHA_INI"]),
        int(d["RODOVIA_REGIME_PICO_MANHA_FIM"]),
        int(d["RODOVIA_REGIME_PICO_TARDE_INI"]),
        int(d["RODOVIA_REGIME_PICO_TARDE_FIM"]),
        int(d["RODOVIA_REGIME_MORTO_INI"]),
        int(d["RODOVIA_REGIME_MORTO_FIM"]),
    )
    return [
        ("Valores alinhados a ENV_DEFAULTS (pico/morto)", cur),
        ("Picos manhã alargados (5–10h)", (5, 10, cur[2], cur[3], cur[4], cur[5])),
        ("Tarde alargada + morto ajustado", (cur[0], cur[1], 17, 21, 22, 5)),
    ]


def load_config(env_path: Optional[Union[str, Path]] = None) -> None:
    """Carrega `.env` (se existir) e aplica os padrões em `os.environ`."""
    path = Path(env_path) if env_path is not None else ROOT / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
    except ImportError:
        pass
    for key, val in ENV_DEFAULTS.items():
        os.environ.setdefault(key, val)


def get_score_decisao_min() -> int:
    """Limiar 0–100 para decisões BUY/SELL no motor de aprendizagem."""
    return max(0, min(100, int(os.environ.get("LEARNING_SCORE_MIN", "65"))))
