"""
database.py — Gerenciamento completo do banco de dados SQLite via aiosqlite.
Contém criação de tabelas, helpers de CRUD e janela deslizante de 30 dias.
"""

import aiosqlite
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Any

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent


def _resolve_db_path() -> str:
    """
    Caminho absoluto para o SQLite do projeto (independe do diretório de trabalho ao iniciar o dashboard).
    Override: PREVISAO_BOT_DB ou SQLITE_DB_PATH (absoluto ou relativo à raiz do repositório).
    """
    env = (os.environ.get("PREVISAO_BOT_DB") or os.environ.get("SQLITE_DB_PATH") or "").strip()
    if env:
        p = Path(env)
        return str(p if p.is_absolute() else (_REPO_ROOT / p))
    return str(_REPO_ROOT / "data" / "previsao_bot.db")


DB_PATH = _resolve_db_path()

# Usuário sintético para AUTO-TRADE do dashboard (ordens reais gravadas no mesmo SQLite)
DASHBOARD_AUTOTRADE_TELEGRAM_ID = -987654321
# Chaves Previsao.io salvas pela aba Configuração do dashboard (criptografadas no SQLite)
DASHBOARD_CONFIG_TELEGRAM_ID = -987654320


# ─────────────────────────────────────────────
# INICIALIZAÇÃO
# ─────────────────────────────────────────────

async def init_db() -> None:
    """Cria todas as tabelas se não existirem."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("PRAGMA journal_mode=WAL")
        await db.execute("PRAGMA foreign_keys=ON")

        # Tabela de usuários
        await db.execute("""
            CREATE TABLE IF NOT EXISTS usuarios (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id     INTEGER UNIQUE NOT NULL,
                username        TEXT,
                api_key_enc     BLOB,
                secret_key_enc  BLOB,
                ativo           INTEGER DEFAULT 0,
                configuracoes   TEXT DEFAULT '{}',
                criado_em       TEXT DEFAULT (datetime('now'))
            )
        """)

        # Histórico de eventos dos últimos 30 dias
        await db.execute("""
            CREATE TABLE IF NOT EXISTS historico_eventos (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                tipo_evento     TEXT NOT NULL,
                market_id       INTEGER,
                selection_id    INTEGER,
                local           TEXT,
                timestamp       TEXT NOT NULL,
                valor           REAL,
                dia_semana      INTEGER,
                hora            INTEGER,
                minuto          INTEGER,
                metadata        TEXT DEFAULT '{}'
            )
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_he_tipo_local
            ON historico_eventos(tipo_evento, local, dia_semana, hora)
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_he_timestamp
            ON historico_eventos(timestamp)
        """)

        # Operações realizadas
        await db.execute("""
            CREATE TABLE IF NOT EXISTS operacoes (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id         INTEGER NOT NULL,
                market_id       INTEGER,
                selection_id    INTEGER,
                evento          TEXT,
                decisao         TEXT,
                preco_entrada   REAL,
                preco_saida     REAL,
                amount          REAL,
                resultado       TEXT,
                lucro           REAL DEFAULT 0,
                score           REAL,
                estrategia      TEXT,
                criado_em       TEXT DEFAULT (datetime('now')),
                resolvido_em    TEXT,
                FOREIGN KEY(user_id) REFERENCES usuarios(id)
            )
        """)

        # Features agregadas (cache de padrões)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS features_agregadas (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                grupo_key       TEXT UNIQUE NOT NULL,
                tipo_evento     TEXT NOT NULL,
                local           TEXT,
                dia_semana      INTEGER,
                faixa_hora      TEXT,
                media           REAL DEFAULT 0,
                desvio_padrao   REAL DEFAULT 0,
                freq_alta       REAL DEFAULT 0,
                freq_baixa      REAL DEFAULT 0,
                tendencia_media REAL DEFAULT 0,
                volatilidade    REAL DEFAULT 0,
                total_amostras  INTEGER DEFAULT 0,
                confianca       REAL DEFAULT 0,
                atualizado_em   TEXT DEFAULT (datetime('now'))
            )
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_fa_grupo
            ON features_agregadas(tipo_evento, local, dia_semana, faixa_hora)
        """)

        # Pesos das estratégias (aprendizado por resultado)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS pesos_estrategias (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                estrategia      TEXT UNIQUE NOT NULL,
                peso            REAL DEFAULT 1.0,
                acertos         INTEGER DEFAULT 0,
                erros           INTEGER DEFAULT 0,
                atualizado_em   TEXT DEFAULT (datetime('now'))
            )
        """)

        # Seed de estratégias padrão
        estrategias = [
            "padrao_historico_horario",
            "comportamento_recente",
            "tendencia_historica",
            "indicadores_tecnicos",
            "anomalia_deteccao",
        ]
        for e in estrategias:
            await db.execute("""
                INSERT OR IGNORE INTO pesos_estrategias(estrategia, peso)
                VALUES (?, 1.0)
            """, (e,))

        await _migrate_operacoes_round_opens_at(db)
        await _migrate_historico_predicoes_tipo(db)
        await _migrate_registro_rodada_evento(db)
        await _migrate_palpita_resultado_rodada(db)
        await _migrate_rua_analise_previsao(db)
        await _migrate_rodovia_analise_previsao(db)
        await _migrate_bitcoin_analise_previsao(db)
        await _migrate_rua_analise_payload_json_column(db)
        await _migrate_rodovia_analise_payload_json_column(db)
        await _migrate_bitcoin_analise_payload_json_column(db)
        await _migrate_palpita_metadata_value_final_column(db)
        await _migrate_palpita_rodovia_local_column(db)
        await _migrate_hub_preferencia_estrategia(db)
        await _migrate_learning_grupo_stats(db)
        await _migrate_operacoes_learning_grupo_key(db)
        await _migrate_hub_chat_memoria(db)
        await _migrate_hub_chat_memoria_anexos(db)
        await _migrate_hub_timezone_aprendizado(db)
        await _migrate_hub_ia_dataset(db)
        await _migrate_optimizer_dimensao_stats(db)

        await db.commit()
        logger.info("Banco de dados inicializado com sucesso.")


async def _migrate_operacoes_round_opens_at(db: aiosqlite.Connection) -> None:
    cur = await db.execute("PRAGMA table_info(operacoes)")
    cols = {row[1] for row in await cur.fetchall()}
    if "round_opens_at" not in cols:
        await db.execute("ALTER TABLE operacoes ADD COLUMN round_opens_at TEXT")


async def _migrate_historico_predicoes_tipo(db: aiosqlite.Connection) -> None:
    """Histórico de resoluções por tipo (bitcoin / rodovia / rua) para análise CERTO/ERRADO."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='historico_predicoes_tipo'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE historico_predicoes_tipo (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            operacao_id         INTEGER NOT NULL UNIQUE,
            user_id             INTEGER NOT NULL,
            tipo_evento         TEXT NOT NULL,
            market_id           INTEGER,
            titulo_mercado      TEXT,
            slug                TEXT,
            round_opens_at      TEXT,
            selection_escolhida_id INTEGER,
            label_escolhida     TEXT,
            selection_vencedora_id INTEGER,
            label_vencedora     TEXT,
            score               REAL,
            preco_entrada       REAL,
            preco_saida         REAL,
            lucro               REAL,
            resultado_financeiro TEXT,
            acerto_predicao     TEXT NOT NULL,
            metadata            TEXT DEFAULT '{}',
            resolvido_em        TEXT DEFAULT (datetime('now')),
            FOREIGN KEY(user_id) REFERENCES usuarios(id)
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_hpt_tipo_resolvido "
        "ON historico_predicoes_tipo(tipo_evento, resolvido_em DESC)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_hpt_user_resolvido "
        "ON historico_predicoes_tipo(user_id, resolvido_em DESC)"
    )


def _acerto_esperado_vs_real(
    esperado_id: Optional[int],
    resultado_id: Optional[int],
) -> str:
    if esperado_id is None or resultado_id is None:
        return "INDETERMINADO"
    return "CERTO" if int(esperado_id) == int(resultado_id) else "ERRADO"


async def _migrate_registro_rodada_evento(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='registro_rodada_evento'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE registro_rodada_evento (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            market_id               INTEGER NOT NULL,
            round_opens_at          TEXT NOT NULL,
            tipo_evento             TEXT NOT NULL,
            pergunta_evento         TEXT,
            duracao_evento          TEXT,
            titulo_mercado          TEXT,
            slug                    TEXT,
            abertura_em             TEXT DEFAULT (datetime('now')),
            esperado_selection_id   INTEGER,
            esperado_label          TEXT,
            esperado_score          REAL,
            candidatos_top_json     TEXT DEFAULT '[]',
            fechamento_em           TEXT,
            resultado_selection_id  INTEGER,
            resultado_label         TEXT,
            acerto_modelo           TEXT,
            texto_comparacao        TEXT,
            operacao_id             INTEGER,
            status                  TEXT NOT NULL DEFAULT 'ABERTO',
            UNIQUE(market_id, round_opens_at)
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_rre_tipo_abertura "
        "ON registro_rodada_evento(tipo_evento, abertura_em DESC)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_rre_status ON registro_rodada_evento(status, market_id)"
    )


async def _migrate_palpita_resultado_rodada(db: aiosqlite.Connection) -> None:
    """Histórico de resultados oficiais das rodadas Rua / Bitcoin / Rodovia (API Palpita)."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='palpita_resultado_rodada'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE palpita_resultado_rodada (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            tipo_evento             TEXT NOT NULL,
            market_id               INTEGER NOT NULL UNIQUE,
            round_opens_at          TEXT,
            round_closes_at         TEXT,
            resolved_at             TEXT,
            titulo_mercado          TEXT,
            slug                    TEXT,
            rodovia_local           TEXT,
            opcao_mais_de_label     TEXT,
            opcao_ate_label         TEXT,
            opcao_mais_de_id        INTEGER,
            opcao_ate_id            INTEGER,
            contagem_final          INTEGER,
            quantidade_passagens    INTEGER,
            resultado_selection_id  INTEGER NOT NULL,
            resultado_label         TEXT NOT NULL,
            api_payload_json        TEXT DEFAULT '{}',
            criado_em               TEXT DEFAULT (datetime('now'))
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_prr_tipo_criado "
        "ON palpita_resultado_rodada(tipo_evento, criado_em DESC)"
    )


async def _migrate_rua_analise_previsao(db: aiosqlite.Connection) -> None:
    """Previsão da análise IA (Mais de vs Até) por mercado Rua; acerto após RESOLVED."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='rua_analise_previsao'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE rua_analise_previsao (
            market_id               INTEGER PRIMARY KEY,
            prob_mais_de            REAL NOT NULL,
            prob_ate                REAL NOT NULL,
            esperado_selection_id   INTEGER,
            esperado_lado           TEXT,
            criado_em               TEXT DEFAULT (datetime('now')),
            acerto_analise          TEXT,
            resolvido_em            TEXT
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_rap_resolvido "
        "ON rua_analise_previsao(resolvido_em DESC)"
    )


async def _migrate_rodovia_analise_previsao(db: aiosqlite.Connection) -> None:
    """Previsão da análise IA por mercado Rodovia (aprendizagem por rodovia/local)."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='rodovia_analise_previsao'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE rodovia_analise_previsao (
            market_id               INTEGER PRIMARY KEY,
            rodovia_local           TEXT,
            prob_mais_de            REAL NOT NULL,
            prob_ate                REAL NOT NULL,
            esperado_selection_id   INTEGER,
            esperado_lado           TEXT,
            criado_em               TEXT DEFAULT (datetime('now')),
            acerto_analise          TEXT,
            resolvido_em            TEXT,
            payload_json            TEXT
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_roap_local_resolvido "
        "ON rodovia_analise_previsao(rodovia_local, resolvido_em DESC)"
    )


async def _migrate_palpita_metadata_value_final_column(db: aiosqlite.Connection) -> None:
    """Contagem oficial `metadata.valueFinal` da Palpita quando o mercado encerra (RSC/API)."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='palpita_resultado_rodada'"
    )
    if not await cur.fetchone():
        return
    cur = await db.execute("PRAGMA table_info(palpita_resultado_rodada)")
    cols = {row[1] for row in await cur.fetchall()}
    if "metadata_value_final" in cols:
        return
    await db.execute(
        "ALTER TABLE palpita_resultado_rodada ADD COLUMN metadata_value_final INTEGER"
    )


async def _migrate_palpita_rodovia_local_column(db: aiosqlite.Connection) -> None:
    """Descrição/local da rodovia para subcategoria no dashboard."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='palpita_resultado_rodada'"
    )
    if not await cur.fetchone():
        return
    cur = await db.execute("PRAGMA table_info(palpita_resultado_rodada)")
    cols = {row[1] for row in await cur.fetchall()}
    if "rodovia_local" in cols:
        return
    await db.execute(
        "ALTER TABLE palpita_resultado_rodada ADD COLUMN rodovia_local TEXT"
    )


async def _migrate_hub_preferencia_estrategia(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hub_preferencia_estrategia'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE hub_preferencia_estrategia (
            tipo_evento     TEXT PRIMARY KEY,
            chave           TEXT NOT NULL,
            taxa            REAL NOT NULL,
            n_amostras      INTEGER NOT NULL DEFAULT 0,
            atualizado_em   TEXT DEFAULT (datetime('now'))
        )
    """)


async def _migrate_learning_grupo_stats(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='learning_grupo_stats'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE learning_grupo_stats (
            grupo_key       TEXT PRIMARY KEY,
            acertos         INTEGER NOT NULL DEFAULT 0,
            erros           INTEGER NOT NULL DEFAULT 0,
            fator           REAL NOT NULL DEFAULT 1.0,
            atualizado_em   TEXT DEFAULT (datetime('now'))
        )
    """)


async def _migrate_optimizer_dimensao_stats(db: aiosqlite.Connection) -> None:
    """Agregados do otimizador (mercado × dimensão × valor) — complementa *_analise_previsao."""
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='optimizer_dimensao_stats'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE optimizer_dimensao_stats (
            mercado         TEXT NOT NULL,
            dimensao        TEXT NOT NULL,
            dim_valor       TEXT NOT NULL,
            acertos         INTEGER NOT NULL DEFAULT 0,
            erros           INTEGER NOT NULL DEFAULT 0,
            taxa_acerto     REAL,
            metadata_json   TEXT DEFAULT '{}',
            atualizado_em   TEXT DEFAULT (datetime('now')),
            PRIMARY KEY (mercado, dimensao, dim_valor)
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_ods_mercado ON optimizer_dimensao_stats(mercado)"
    )


async def _migrate_operacoes_learning_grupo_key(db: aiosqlite.Connection) -> None:
    cur = await db.execute("PRAGMA table_info(operacoes)")
    cols = {row[1] for row in await cur.fetchall()}
    if "learning_grupo_key" not in cols:
        await db.execute("ALTER TABLE operacoes ADD COLUMN learning_grupo_key TEXT")


async def _migrate_hub_chat_memoria(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hub_chat_sessoes'"
    )
    if not await cur.fetchone():
        await db.execute("""
            CREATE TABLE hub_chat_sessoes (
                session_id       TEXT PRIMARY KEY,
                titulo           TEXT,
                metadata         TEXT DEFAULT '{}',
                criado_em        TEXT DEFAULT (datetime('now')),
                atualizado_em    TEXT DEFAULT (datetime('now'))
            )
        """)
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_hub_chat_sessoes_atualizado "
            "ON hub_chat_sessoes(atualizado_em DESC)"
        )
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hub_chat_mensagens'"
    )
    if not await cur.fetchone():
        await db.execute("""
            CREATE TABLE hub_chat_mensagens (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id       TEXT NOT NULL,
                role             TEXT NOT NULL,
                content          TEXT NOT NULL,
                criado_em        TEXT DEFAULT (datetime('now')),
                FOREIGN KEY(session_id) REFERENCES hub_chat_sessoes(session_id) ON DELETE CASCADE
            )
        """)
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_hub_chat_msg_sessao_id "
            "ON hub_chat_mensagens(session_id, id DESC)"
        )


async def _migrate_hub_chat_memoria_anexos(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hub_chat_memoria_anexos'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE hub_chat_memoria_anexos (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id       TEXT,
            titulo           TEXT,
            content          TEXT NOT NULL,
            tags             TEXT DEFAULT '',
            criado_em        TEXT DEFAULT (datetime('now'))
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_hub_memoria_anexos_criado "
        "ON hub_chat_memoria_anexos(criado_em DESC)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_hub_memoria_anexos_sessao "
        "ON hub_chat_memoria_anexos(session_id, id DESC)"
    )


async def _migrate_hub_timezone_aprendizado(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hub_timezone_aprendizado'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE hub_timezone_aprendizado (
            alias_norm       TEXT PRIMARY KEY,
            alias_label      TEXT,
            timezone_id      TEXT NOT NULL,
            fonte            TEXT DEFAULT 'manual',
            atualizado_em    TEXT DEFAULT (datetime('now'))
        )
    """)


async def _migrate_hub_ia_dataset(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='hub_ia_dataset'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE hub_ia_dataset (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id       TEXT,
            input_text       TEXT NOT NULL,
            output_ideal     TEXT NOT NULL,
            tags             TEXT DEFAULT '',
            criado_em        TEXT DEFAULT (datetime('now'))
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_hub_ia_dataset_criado "
        "ON hub_ia_dataset(criado_em DESC)"
    )


def _learning_grupo_min_samples() -> int:
    return max(1, int(os.environ.get("LEARNING_GRUPO_MIN_SAMPLES", "3")))


def _learning_grupo_fator_bounds() -> tuple[float, float]:
    lo = float(os.environ.get("LEARNING_GRUPO_FATOR_MIN", "0.75"))
    hi = float(os.environ.get("LEARNING_GRUPO_FATOR_MAX", "1.25"))
    return max(0.1, min(2.0, lo)), max(0.1, min(2.0, hi))


def _fator_from_counts(acertos: int, erros: int) -> float:
    n = acertos + erros
    lo, hi = _learning_grupo_fator_bounds()
    if n <= 0:
        return 1.0
    rate = acertos / n
    raw = 0.75 + 0.5 * rate
    return max(lo, min(hi, raw))


async def get_learning_grupo_fator(grupo_key: str) -> float:
    if not grupo_key:
        return 1.0
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT acertos, erros FROM learning_grupo_stats WHERE grupo_key = ?",
            (grupo_key,),
        )
        row = await cur.fetchone()
    if not row:
        return 1.0
    acertos, erros = int(row[0] or 0), int(row[1] or 0)
    n = acertos + erros
    if n < _learning_grupo_min_samples():
        return 1.0
    return _fator_from_counts(acertos, erros)


async def bump_learning_grupo_feedback(grupo_key: Optional[str], win: bool) -> None:
    if not grupo_key:
        return
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR IGNORE INTO learning_grupo_stats (grupo_key) VALUES (?)",
            (grupo_key,),
        )
        if win:
            await db.execute(
                "UPDATE learning_grupo_stats SET acertos = acertos + 1, "
                "atualizado_em = datetime('now') WHERE grupo_key = ?",
                (grupo_key,),
            )
        else:
            await db.execute(
                "UPDATE learning_grupo_stats SET erros = erros + 1, "
                "atualizado_em = datetime('now') WHERE grupo_key = ?",
                (grupo_key,),
            )
        cur = await db.execute(
            "SELECT acertos, erros FROM learning_grupo_stats WHERE grupo_key = ?",
            (grupo_key,),
        )
        row = await cur.fetchone()
        if not row:
            await db.commit()
            return
        acertos, erros = int(row[0] or 0), int(row[1] or 0)
        fator = _fator_from_counts(acertos, erros)
        await db.execute(
            "UPDATE learning_grupo_stats SET fator = ? WHERE grupo_key = ?",
            (fator, grupo_key),
        )
        await db.commit()


async def _migrate_rua_analise_payload_json_column(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='rua_analise_previsao'"
    )
    if not await cur.fetchone():
        return
    cur = await db.execute("PRAGMA table_info(rua_analise_previsao)")
    cols = {row[1] for row in await cur.fetchall()}
    if "payload_json" in cols:
        return
    await db.execute("ALTER TABLE rua_analise_previsao ADD COLUMN payload_json TEXT")


async def _migrate_bitcoin_analise_previsao(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='bitcoin_analise_previsao'"
    )
    if await cur.fetchone():
        return
    await db.execute("""
        CREATE TABLE bitcoin_analise_previsao (
            market_id               INTEGER PRIMARY KEY,
            prob_sobe               REAL NOT NULL,
            prob_desce              REAL NOT NULL,
            esperado_selection_id   INTEGER,
            esperado_lado           TEXT,
            criado_em               TEXT DEFAULT (datetime('now')),
            acerto_analise          TEXT,
            resolvido_em            TEXT,
            payload_json            TEXT
        )
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_btap_resolvido "
        "ON bitcoin_analise_previsao(resolvido_em DESC)"
    )


async def _migrate_rodovia_analise_payload_json_column(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='rodovia_analise_previsao'"
    )
    if not await cur.fetchone():
        return
    cur = await db.execute("PRAGMA table_info(rodovia_analise_previsao)")
    cols = {row[1] for row in await cur.fetchall()}
    if "payload_json" in cols:
        return
    await db.execute("ALTER TABLE rodovia_analise_previsao ADD COLUMN payload_json TEXT")


async def _migrate_bitcoin_analise_payload_json_column(db: aiosqlite.Connection) -> None:
    cur = await db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='bitcoin_analise_previsao'"
    )
    if not await cur.fetchone():
        return
    cur = await db.execute("PRAGMA table_info(bitcoin_analise_previsao)")
    cols = {row[1] for row in await cur.fetchall()}
    if "payload_json" in cols:
        return
    await db.execute("ALTER TABLE bitcoin_analise_previsao ADD COLUMN payload_json TEXT")


async def mercado_rua_ja_tem_resultado_oficial(market_id: int) -> bool:
    """
    True só quando já existe vencedor oficial (resultado_selection_id) em palpita.
    Com linha OPEN ainda sem resultado, devolve False — permite gravar `rua_analise_previsao`.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT 1 FROM palpita_resultado_rodada
            WHERE tipo_evento = 'rua' AND market_id = ?
              AND COALESCE(resultado_selection_id, 0) > 0
            LIMIT 1
            """,
            (int(market_id),),
        )
        return (await cur.fetchone()) is not None


def _esperado_lado_probabilidade(
    prob_mais_de: float,
    prob_ate: float,
    opcao_mais_de_id: Optional[int],
    opcao_ate_id: Optional[int],
) -> tuple[Optional[int], Optional[str]]:
    if opcao_mais_de_id is None or opcao_ate_id is None:
        return None, None
    if prob_mais_de > prob_ate:
        return int(opcao_mais_de_id), "mais_de"
    if prob_ate > prob_mais_de:
        return int(opcao_ate_id), "ate"
    return None, "empate"


async def tentar_persistir_analise_rua_inicial(
    market_id: int,
    payload: dict[str, Any],
    opcao_mais_de_id: Optional[int],
    opcao_ate_id: Optional[int],
) -> bool:
    """
    Grava a análise completa **uma única vez** por mercado (primeira geração).
    Não atualiza linhas existentes. Retorna True se inseriu.
    """
    mid = int(market_id)
    if await mercado_rua_ja_tem_resultado_oficial(mid):
        return False
    if opcao_mais_de_id is None or opcao_ate_id is None:
        return False
    pm = payload.get("probabilidade_mais_de")
    pa = payload.get("probabilidade_ate")
    if pm is None or pa is None:
        return False
    existing = await obter_rua_analise_previsao(mid)
    if existing:
        return False
    # Alinhar ao que o hub considera ENTRADA (entrada.lado), não só ao maior de pm/pa —
    # o blend pode deixar P(ate)>P(mais) enquanto entrada_lado_ia for «mais_de» (corrigido em _aplicar_entrada_integrada).
    entrada = payload.get("entrada") if isinstance(payload, dict) else None
    entrada_lado = None
    if isinstance(entrada, dict):
        entrada_lado = str(entrada.get("lado") or "").strip().lower()
    if entrada_lado in {"mais_de", "ate"}:
        esp_id = int(opcao_mais_de_id) if entrada_lado == "mais_de" else int(opcao_ate_id)
        esp_lado = entrada_lado
    else:
        esp_id, esp_lado = _esperado_lado_probabilidade(
            float(pm), float(pa), int(opcao_mais_de_id), int(opcao_ate_id)
        )
    payload_json = json.dumps(payload, ensure_ascii=False, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO rua_analise_previsao (
                market_id, prob_mais_de, prob_ate,
                esperado_selection_id, esperado_lado, criado_em, acerto_analise, resolvido_em,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, datetime('now'), NULL, NULL, ?)
            """,
            (
                mid,
                float(pm),
                float(pa),
                esp_id,
                esp_lado,
                payload_json,
            ),
        )
        await db.commit()
    # Se o resultado já estava em palpita (ex.: análise gravada depois da resolução), marca acerto já.
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT COALESCE(resultado_selection_id, 0) FROM palpita_resultado_rodada
            WHERE market_id = ? AND tipo_evento = 'rua' LIMIT 1
            """,
            (mid,),
        )
        pr = await cur.fetchone()
    if pr and int(pr[0] or 0) > 0:
        await marcar_acerto_analise_apos_resultado_rua(mid, int(pr[0]))
    return True


async def obter_rodovia_analise_previsao(market_id: int) -> Optional[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM rodovia_analise_previsao WHERE market_id = ?",
            (int(market_id),),
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def obter_payload_analise_rodovia_json(market_id: int) -> Optional[dict[str, Any]]:
    row = await obter_rodovia_analise_previsao(int(market_id))
    if not row or not row.get("payload_json"):
        return None
    try:
        raw = row["payload_json"]
        if isinstance(raw, dict):
            return dict(raw)
        return json.loads(str(raw))
    except Exception:
        return None


async def tentar_persistir_analise_rodovia_inicial(
    market_id: int,
    rodovia_local: Optional[str],
    payload: dict[str, Any],
    opcao_mais_de_id: Optional[int],
    opcao_ate_id: Optional[int],
) -> bool:
    mid = int(market_id)
    if opcao_mais_de_id is None or opcao_ate_id is None:
        return False
    pm = payload.get("probabilidade_mais_de")
    pa = payload.get("probabilidade_ate")
    if pm is None or pa is None:
        return False
    existing = await obter_rodovia_analise_previsao(mid)
    if existing:
        return False
    entrada = payload.get("entrada") if isinstance(payload, dict) else None
    entrada_lado = None
    if isinstance(entrada, dict):
        entrada_lado = str(entrada.get("lado") or "").strip().lower()
    if entrada_lado in {"mais_de", "ate"}:
        esp_lado = entrada_lado
        esp_id = int(opcao_mais_de_id) if entrada_lado == "mais_de" else int(opcao_ate_id)
    else:
        esp_id, esp_lado = _esperado_lado_probabilidade(
            float(pm), float(pa), int(opcao_mais_de_id), int(opcao_ate_id)
        )
    payload_json = json.dumps(payload, ensure_ascii=False, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        loc_grav = (rodovia_local or "").strip() or None
        await db.execute(
            """
            INSERT INTO rodovia_analise_previsao (
                market_id, rodovia_local, prob_mais_de, prob_ate,
                esperado_selection_id, esperado_lado, criado_em, acerto_analise, resolvido_em,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, datetime('now'), NULL, NULL, ?)
            """,
            (
                mid,
                loc_grav,
                float(pm),
                float(pa),
                esp_id,
                esp_lado,
                payload_json,
            ),
        )
        await db.commit()
    if loc_grav:
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                """
                UPDATE palpita_resultado_rodada
                SET rodovia_local = ?
                WHERE market_id = ? AND tipo_evento = 'rodovia'
                  AND (
                    rodovia_local IS NULL OR trim(rodovia_local) = ''
                    OR lower(trim(rodovia_local)) IN ('rodovia', 'rodovia (5 minutos): quantos carros?')
                  )
                """,
                (loc_grav, mid),
            )
            await db.commit()
    return True


async def marcar_acerto_analise_apos_resultado_rodovia(
    market_id: int,
    resultado_selection_id: int,
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT esperado_selection_id, esperado_lado FROM rodovia_analise_previsao WHERE market_id = ?",
            (int(market_id),),
        )
        row = await cur.fetchone()
        if not row:
            return
        esp_id = row["esperado_selection_id"]
        lado = row["esperado_lado"]
        if esp_id is None or lado == "empate" or lado is None:
            acerto = "INDETERMINADO"
        elif int(esp_id) == int(resultado_selection_id):
            acerto = "CERTO"
        else:
            acerto = "ERRADO"
        await db.execute(
            """
            UPDATE rodovia_analise_previsao
            SET acerto_analise = ?, resolvido_em = datetime('now')
            WHERE market_id = ? AND acerto_analise IS NULL
            """,
            (acerto, int(market_id)),
        )
        await db.commit()


async def estatisticas_acertos_analise_rodovia() -> dict[str, Any]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT acerto_analise, rowid
            FROM rodovia_analise_previsao
            WHERE acerto_analise IN ('CERTO', 'ERRADO')
            ORDER BY rowid DESC
            """
        )
        rows = [dict(r) for r in await cur.fetchall()]
    def janela(n: int) -> dict[str, int]:
        sl = rows[: max(0, min(n, len(rows)))]
        return {
            "acertos": sum(1 for r in sl if r["acerto_analise"] == "CERTO"),
            "erros": sum(1 for r in sl if r["acerto_analise"] == "ERRADO"),
        }
    return {
        "ultimas_10": janela(10),
        "ultimas_50": janela(50),
        "total": {
            "acertos": sum(1 for r in rows if r["acerto_analise"] == "CERTO"),
            "erros": sum(1 for r in rows if r["acerto_analise"] == "ERRADO"),
        },
    }


async def listar_ultimos_acertos_analise_rodovia_detalhe(
    rodovia_local: Optional[str] = None,
    limite: int = 20,
) -> list[dict[str, Any]]:
    lim = max(1, min(int(limite), 120))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if rodovia_local:
            cur = await db.execute(
                """
                SELECT market_id, rodovia_local, esperado_lado, acerto_analise, prob_mais_de, prob_ate
                FROM rodovia_analise_previsao
                WHERE acerto_analise IN ('CERTO', 'ERRADO')
                  AND lower(coalesce(rodovia_local, '')) = lower(?)
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (str(rodovia_local), lim),
            )
        else:
            cur = await db.execute(
                """
                SELECT market_id, rodovia_local, esperado_lado, acerto_analise, prob_mais_de, prob_ate
                FROM rodovia_analise_previsao
                WHERE acerto_analise IN ('CERTO', 'ERRADO')
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (lim,),
            )
        return [dict(r) for r in await cur.fetchall()]


def _esperado_lado_sobe_desce(
    prob_sobe: float,
    prob_desce: float,
    opcao_sobe_id: Optional[int],
    opcao_desce_id: Optional[int],
) -> tuple[Optional[int], Optional[str]]:
    if opcao_sobe_id is None or opcao_desce_id is None:
        return None, None
    if prob_sobe > prob_desce:
        return int(opcao_sobe_id), "sobe"
    if prob_desce > prob_sobe:
        return int(opcao_desce_id), "desce"
    return None, "empate"


async def obter_bitcoin_analise_previsao(market_id: int) -> Optional[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM bitcoin_analise_previsao WHERE market_id = ?",
            (int(market_id),),
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def obter_payload_analise_bitcoin_json(market_id: int) -> Optional[dict[str, Any]]:
    row = await obter_bitcoin_analise_previsao(int(market_id))
    if not row or not row.get("payload_json"):
        return None
    try:
        raw = row["payload_json"]
        if isinstance(raw, dict):
            return dict(raw)
        return json.loads(str(raw))
    except Exception:
        return None


async def tentar_persistir_analise_bitcoin_inicial(
    market_id: int,
    payload: dict[str, Any],
    opcao_sobe_id: Optional[int],
    opcao_desce_id: Optional[int],
) -> bool:
    mid = int(market_id)
    if opcao_sobe_id is None or opcao_desce_id is None:
        return False
    ps = payload.get("probabilidade_sobe")
    pd = payload.get("probabilidade_desce")
    if ps is None or pd is None:
        return False
    existing = await obter_bitcoin_analise_previsao(mid)
    if existing:
        return False
    entrada = payload.get("entrada") if isinstance(payload, dict) else None
    entrada_lado = None
    if isinstance(entrada, dict):
        entrada_lado = str(entrada.get("lado") or "").strip().lower()
    if entrada_lado in {"sobe", "desce"}:
        esp_lado = entrada_lado
        esp_id = int(opcao_sobe_id) if entrada_lado == "sobe" else int(opcao_desce_id)
    else:
        esp_id, esp_lado = _esperado_lado_sobe_desce(
            float(ps), float(pd), int(opcao_sobe_id), int(opcao_desce_id)
        )
    payload_json = json.dumps(payload, ensure_ascii=False, default=str)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO bitcoin_analise_previsao (
                market_id, prob_sobe, prob_desce,
                esperado_selection_id, esperado_lado, criado_em, acerto_analise, resolvido_em,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, datetime('now'), NULL, NULL, ?)
            """,
            (
                mid,
                float(ps),
                float(pd),
                esp_id,
                esp_lado,
                payload_json,
            ),
        )
        await db.commit()
    return True


async def marcar_acerto_analise_apos_resultado_bitcoin(
    market_id: int,
    resultado_selection_id: int,
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT esperado_selection_id, esperado_lado FROM bitcoin_analise_previsao WHERE market_id = ?",
            (int(market_id),),
        )
        row = await cur.fetchone()
        if not row:
            return
        esp_id = row["esperado_selection_id"]
        lado = row["esperado_lado"]
        if esp_id is None or lado == "empate" or lado is None:
            acerto = "INDETERMINADO"
        elif int(esp_id) == int(resultado_selection_id):
            acerto = "CERTO"
        else:
            acerto = "ERRADO"
        await db.execute(
            """
            UPDATE bitcoin_analise_previsao
            SET acerto_analise = ?, resolvido_em = datetime('now')
            WHERE market_id = ? AND acerto_analise IS NULL
            """,
            (acerto, int(market_id)),
        )
        await db.commit()


async def estatisticas_acertos_analise_bitcoin() -> dict[str, Any]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT acerto_analise, rowid
            FROM bitcoin_analise_previsao
            WHERE acerto_analise IN ('CERTO', 'ERRADO')
            ORDER BY rowid DESC
            """
        )
        rows = [dict(r) for r in await cur.fetchall()]

    def janela(n: int) -> dict[str, int]:
        sl = rows[: max(0, min(n, len(rows)))]
        return {
            "acertos": sum(1 for r in sl if r["acerto_analise"] == "CERTO"),
            "erros": sum(1 for r in sl if r["acerto_analise"] == "ERRADO"),
        }

    return {
        "ultimas_10": janela(10),
        "ultimas_50": janela(50),
        "total": {
            "acertos": sum(1 for r in rows if r["acerto_analise"] == "CERTO"),
            "erros": sum(1 for r in rows if r["acerto_analise"] == "ERRADO"),
        },
    }


async def obter_payload_analise_rua_json(market_id: int) -> Optional[dict[str, Any]]:
    """Devolve o dicionário gravado na primeira análise, se existir."""
    row = await obter_rua_analise_previsao(int(market_id))
    if not row or not row.get("payload_json"):
        return None
    try:
        raw = row["payload_json"]
        if isinstance(raw, dict):
            return dict(raw)
        return json.loads(str(raw))
    except Exception:
        return None


async def obter_rua_analise_previsao(market_id: int) -> Optional[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM rua_analise_previsao WHERE market_id = ?",
            (int(market_id),),
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def reparar_rua_esperado_de_entrada_payload(limite: int = 15) -> int:
    """
    Corrige linhas antigas em que esperado_* foi gravado só por pm/pa e não por `entrada.lado`
    (mesma regra que tentar_persistir_analise_rua_inicial). Recalcula acerto_analise.
    """
    limite = max(1, min(int(limite), 120))
    nfix = 0
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT r.market_id, r.esperado_selection_id, r.esperado_lado, r.payload_json,
                   pr.opcao_mais_de_id, pr.opcao_ate_id, pr.resultado_selection_id
            FROM rua_analise_previsao r
            INNER JOIN palpita_resultado_rodada pr
              ON pr.market_id = r.market_id AND pr.tipo_evento = 'rua'
            WHERE COALESCE(pr.resultado_selection_id, 0) > 0
              AND r.payload_json IS NOT NULL AND length(trim(r.payload_json)) > 2
            ORDER BY r.rowid DESC
            LIMIT 400
            """
        )
        rows = await cur.fetchall()

    for row in rows:
        if nfix >= limite:
            break
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except Exception:
            continue
        entrada = payload.get("entrada") if isinstance(payload, dict) else None
        entrada_lado = None
        if isinstance(entrada, dict):
            entrada_lado = str(entrada.get("lado") or "").strip().lower()
        oid_m, oid_a = row["opcao_mais_de_id"], row["opcao_ate_id"]
        if oid_m is None or oid_a is None:
            continue
        if entrada_lado not in {"mais_de", "ate"}:
            continue
        new_id = int(oid_m) if entrada_lado == "mais_de" else int(oid_a)
        new_lado = entrada_lado
        old_id = int(row["esperado_selection_id"] or 0)
        old_lado = str(row["esperado_lado"] or "").strip().lower()
        if old_id == new_id and old_lado == new_lado:
            continue
        mid = int(row["market_id"])
        rid = int(row["resultado_selection_id"])
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                """
                UPDATE rua_analise_previsao
                SET esperado_selection_id = ?, esperado_lado = ?, acerto_analise = NULL
                WHERE market_id = ?
                """,
                (new_id, new_lado, mid),
            )
            await db.commit()
        await marcar_acerto_analise_apos_resultado_rua(mid, rid)
        nfix += 1
    return nfix


async def marcar_acerto_analise_apos_resultado_rua(
    market_id: int,
    resultado_selection_id: int,
) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT esperado_selection_id, esperado_lado FROM rua_analise_previsao WHERE market_id = ?",
            (int(market_id),),
        )
        row = await cur.fetchone()
        if not row:
            return
        esp_id = row["esperado_selection_id"]
        lado = row["esperado_lado"]
        if esp_id is None or lado == "empate" or lado is None:
            acerto = "INDETERMINADO"
        elif int(esp_id) == int(resultado_selection_id):
            acerto = "CERTO"
        else:
            acerto = "ERRADO"
        await db.execute(
            """
            UPDATE rua_analise_previsao
            SET acerto_analise = ?, resolvido_em = datetime('now')
            WHERE market_id = ? AND acerto_analise IS NULL
            """,
            (acerto, int(market_id)),
        )
        await db.commit()


async def estatisticas_acertos_analise_rua() -> dict[str, Any]:
    """Últimas 10 / 50 / total: só linhas com CERTO ou ERRADO (ordem por id DESC = mais recentes primeiro)."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT acerto_analise, rowid
            FROM rua_analise_previsao
            WHERE acerto_analise IN ('CERTO', 'ERRADO')
            ORDER BY rowid DESC
            """
        )
        rows = [dict(r) for r in await cur.fetchall()]

    def janela(n: int) -> dict[str, int]:
        sl = rows[: max(0, min(n, len(rows)))]
        return {
            "acertos": sum(1 for r in sl if r["acerto_analise"] == "CERTO"),
            "erros": sum(1 for r in sl if r["acerto_analise"] == "ERRADO"),
        }

    return {
        "ultimas_10": janela(10),
        "ultimas_50": janela(50),
        "total": {
            "acertos": sum(1 for r in rows if r["acerto_analise"] == "CERTO"),
            "erros": sum(1 for r in rows if r["acerto_analise"] == "ERRADO"),
        },
    }


async def listar_ultimos_acertos_analise_rua_detalhe(limite: int = 15) -> list[dict[str, Any]]:
    """
    Últimas previsões Rua já resolvidas (CERTO ou ERRADO), com probabilidades gravadas —
    para o modelo de IA calibrar confiança face ao histórico de acertos do próprio hub.
    """
    lim = max(1, min(int(limite), 120))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT market_id, esperado_lado, acerto_analise, prob_mais_de, prob_ate
            FROM rua_analise_previsao
            WHERE acerto_analise IN ('CERTO', 'ERRADO')
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (lim,),
        )
        return [dict(r) for r in await cur.fetchall()]


async def listar_ultimos_acertos_analise_bitcoin_detalhe(limite: int = 15) -> list[dict[str, Any]]:
    """Últimas previsões Bitcoin resolvidas (CERTO/ERRADO) para métricas e dropout do hub."""
    lim = max(1, min(int(limite), 120))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT market_id, esperado_lado, acerto_analise, prob_sobe, prob_desce
            FROM bitcoin_analise_previsao
            WHERE acerto_analise IN ('CERTO', 'ERRADO')
            ORDER BY rowid DESC
            LIMIT ?
            """,
            (lim,),
        )
        return [dict(r) for r in await cur.fetchall()]


def _tabela_analise_por_tipo(tipo_evento: str) -> Optional[str]:
    t = (tipo_evento or "").strip().lower()
    return {
        "rua": "rua_analise_previsao",
        "rodovia": "rodovia_analise_previsao",
        "bitcoin": "bitcoin_analise_previsao",
    }.get(t)


async def estatisticas_acertos_analise_hoje(tipo_evento: str) -> dict[str, Any]:
    """
    Taxa de acerto do dia atual (timezone local do servidor), por tipo.
    """
    tab = _tabela_analise_por_tipo(tipo_evento)
    if not tab:
        return {"tipo_evento": tipo_evento, "acertos": 0, "erros": 0, "total": 0, "taxa_acerto": 0.0}
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            f"""
            SELECT
              SUM(CASE WHEN acerto_analise = 'CERTO' THEN 1 ELSE 0 END) AS acertos,
              SUM(CASE WHEN acerto_analise = 'ERRADO' THEN 1 ELSE 0 END) AS erros
            FROM {tab}
            WHERE acerto_analise IN ('CERTO', 'ERRADO')
              AND date(COALESCE(resolvido_em, criado_em), 'localtime') = date('now', 'localtime')
            """
        )
        row = await cur.fetchone()
    ac = int((row["acertos"] if row and row["acertos"] is not None else 0) or 0)
    er = int((row["erros"] if row and row["erros"] is not None else 0) or 0)
    total = ac + er
    taxa = (ac * 100.0 / total) if total > 0 else 0.0
    return {
        "tipo_evento": (tipo_evento or "").strip().lower(),
        "acertos": ac,
        "erros": er,
        "total": total,
        "taxa_acerto": round(taxa, 2),
    }


# ─────────────────────────────────────────────
# USUÁRIOS
# ─────────────────────────────────────────────

async def get_usuario(telegram_id: int) -> Optional[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM usuarios WHERE telegram_id = ?", (telegram_id,)
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def upsert_usuario(telegram_id: int, username: str = None) -> int:
    """Cria usuário se não existir; retorna o id interno."""
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT id FROM usuarios WHERE telegram_id = ?", (telegram_id,)
        )
        row = await cur.fetchone()
        if row:
            return row[0]
        cur = await db.execute(
            "INSERT INTO usuarios(telegram_id, username) VALUES(?, ?)",
            (telegram_id, username),
        )
        await db.commit()
        return cur.lastrowid


async def salvar_credenciais(telegram_id: int, api_key_enc: bytes, secret_key_enc: bytes) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            UPDATE usuarios
            SET api_key_enc = ?, secret_key_enc = ?
            WHERE telegram_id = ?
        """, (api_key_enc, secret_key_enc, telegram_id))
        await db.commit()


async def limpar_credenciais_usuario(telegram_id: int) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            UPDATE usuarios SET api_key_enc = NULL, secret_key_enc = NULL
            WHERE telegram_id = ?
            """,
            (telegram_id,),
        )
        await db.commit()


async def set_ativo(telegram_id: int, ativo: bool) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE usuarios SET ativo = ? WHERE telegram_id = ?",
            (1 if ativo else 0, telegram_id),
        )
        await db.commit()


async def get_config(telegram_id: int) -> dict:
    usuario = await get_usuario(telegram_id)
    if not usuario:
        return {}
    return json.loads(usuario.get("configuracoes") or "{}")


async def set_config(telegram_id: int, config: dict) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE usuarios SET configuracoes = ? WHERE telegram_id = ?",
            (json.dumps(config, ensure_ascii=False), telegram_id),
        )
        await db.commit()


async def listar_usuarios_ativos() -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM usuarios WHERE ativo = 1 AND api_key_enc IS NOT NULL"
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


# ─────────────────────────────────────────────
# HISTÓRICO DE EVENTOS
# ─────────────────────────────────────────────

async def inserir_evento(
    tipo_evento: str,
    market_id: int,
    selection_id: int,
    local: str,
    valor: float,
    metadata: dict = None,
    timestamp: datetime = None,
) -> None:
    ts = timestamp or datetime.now(timezone.utc)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            INSERT INTO historico_eventos
            (tipo_evento, market_id, selection_id, local, timestamp,
             valor, dia_semana, hora, minuto, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            tipo_evento, market_id, selection_id, local,
            ts.isoformat(),
            valor,
            ts.weekday(),
            ts.hour,
            ts.minute,
            json.dumps(metadata or {}, ensure_ascii=False),
        ))
        await db.commit()


async def purgar_eventos_antigos() -> int:
    """Remove eventos com mais de 30 dias. Retorna número de linhas removidas."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "DELETE FROM historico_eventos WHERE timestamp < ?", (cutoff,)
        )
        await db.commit()
        removed = cur.rowcount
    if removed > 0:
        logger.info(f"Purgados {removed} eventos com mais de 30 dias.")
    return removed


async def buscar_eventos_grupo(
    tipo_evento: str,
    local: str,
    dia_semana: int,
    hora: int,
    janela_min: int = 10,
    minuto: Optional[int] = None,
    limite: int = 50,
) -> list[dict]:
    """
    Retorna eventos do mesmo grupo (tipo, local, dia, faixa de horário).
    Usa janela de hora completa se a faixa de 10min tiver < 5 amostras.
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    lim = max(1, min(int(limite), 300))
    mm = int(minuto if minuto is not None else 0) % 60
    half = max(1, int(janela_min) // 2)
    min_ini = max(0, mm - half)
    min_fim = min(59, mm + half)

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        # Busca contextual: mesmo tipo/local/dia/hora e minutos próximos ao momento atual.
        cur = await db.execute("""
            SELECT * FROM historico_eventos
            WHERE tipo_evento = ?
              AND local = ?
              AND dia_semana = ?
              AND hora = ?
              AND minuto >= ?
              AND minuto <= ?
              AND timestamp >= ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (tipo_evento, local, dia_semana, hora, min_ini, min_fim, cutoff, lim))
        rows = await cur.fetchall()

        if len(rows) < 5:
            # Fallback: hora completa (mais dados para cálculo estatístico)
            cur = await db.execute("""
                SELECT * FROM historico_eventos
                WHERE tipo_evento = ?
                  AND local = ?
                  AND dia_semana = ?
                  AND hora = ?
                  AND timestamp >= ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (tipo_evento, local, dia_semana, hora, cutoff, lim))
            rows = await cur.fetchall()

        return [dict(r) for r in rows]


async def buscar_eventos_janela_atual(
    tipo_evento: str,
    dia_semana: int,
    hora: int,
    minuto: int,
    local: Optional[str] = None,
    janela_min: int = 5,
    limite: int = 80,
) -> list[dict]:
    """
    Janela curta "agora": mesmo mercado/dia e faixa de minutos ao redor do minuto atual.
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    lim = max(1, min(int(limite), 300))
    mm = int(minuto) % 60
    half = max(1, int(janela_min))
    min_ini = max(0, mm - half)
    min_fim = min(59, mm + half)

    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if (local or "").strip():
            cur = await db.execute(
                """
                SELECT * FROM historico_eventos
                WHERE tipo_evento = ?
                  AND local = ?
                  AND dia_semana = ?
                  AND hora = ?
                  AND minuto >= ?
                  AND minuto <= ?
                  AND timestamp >= ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (tipo_evento, local, dia_semana, hora, min_ini, min_fim, cutoff, lim),
            )
        else:
            cur = await db.execute(
                """
                SELECT * FROM historico_eventos
                WHERE tipo_evento = ?
                  AND dia_semana = ?
                  AND hora = ?
                  AND minuto >= ?
                  AND minuto <= ?
                  AND timestamp >= ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (tipo_evento, dia_semana, hora, min_ini, min_fim, cutoff, lim),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def buscar_eventos_recentes(
    tipo_evento: str,
    selection_id: int,
    limite: int = 20,
) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("""
            SELECT * FROM historico_eventos
            WHERE tipo_evento = ? AND selection_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (tipo_evento, selection_id, limite))
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def buscar_eventos_recentes_por_local(
    tipo_evento: str,
    local: str,
    limite: int = 40,
) -> list[dict]:
    """
    Histórico por chave de local (ex. br116:Mais de 80) — ver utils.event_local.chave_local_evento.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("""
            SELECT * FROM historico_eventos
            WHERE tipo_evento = ? AND local = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (tipo_evento, local, limite))
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def buscar_historico_bitcoin_timeframe(
    timeframe: str = "5min",
    limite: int = 100,
) -> list[dict]:
    """
    Retorna histórico de BTC por timeframe (se existir em metadata.timeframe),
    com fallback para últimos registros BTC.
    """
    tf = (timeframe or "5min").strip().lower()
    lim = max(1, min(int(limite), 500))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT *
            FROM historico_eventos
            WHERE tipo_evento = 'bitcoin'
              AND (
                    lower(COALESCE(json_extract(metadata, '$.timeframe'), '')) = ?
                    OR lower(COALESCE(json_extract(metadata, '$.intervalo'), '')) = ?
                  )
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (tf, tf, lim),
        )
        rows = await cur.fetchall()
        if not rows:
            cur = await db.execute(
                """
                SELECT *
                FROM historico_eventos
                WHERE tipo_evento = 'bitcoin'
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (lim,),
            )
            rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def listar_ultimos_eventos_globais(limite: int = 80) -> list[dict]:
    """Últimos ticks gravados no histórico (coletor / simulação), qualquer tipo."""
    limite = max(10, min(int(limite), 300))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT tipo_evento, market_id, selection_id, local, timestamp, valor, metadata
            FROM historico_eventos
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limite,),
        )
        out = []
        for r in await cur.fetchall():
            d = dict(r)
            out.append(d)
        return out


# ─────────────────────────────────────────────
# FEATURES AGREGADAS
# ─────────────────────────────────────────────

async def upsert_feature(
    tipo_evento: str,
    local: str,
    dia_semana: int,
    faixa_hora: str,
    media: float,
    desvio_padrao: float,
    freq_alta: float,
    freq_baixa: float,
    tendencia_media: float,
    volatilidade: float,
    total_amostras: int,
    confianca: float,
) -> None:
    grupo_key = f"{tipo_evento}:{local}:{dia_semana}:{faixa_hora}"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            INSERT INTO features_agregadas
            (grupo_key, tipo_evento, local, dia_semana, faixa_hora,
             media, desvio_padrao, freq_alta, freq_baixa,
             tendencia_media, volatilidade, total_amostras, confianca, atualizado_em)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(grupo_key) DO UPDATE SET
                media           = excluded.media,
                desvio_padrao   = excluded.desvio_padrao,
                freq_alta       = excluded.freq_alta,
                freq_baixa      = excluded.freq_baixa,
                tendencia_media = excluded.tendencia_media,
                volatilidade    = excluded.volatilidade,
                total_amostras  = excluded.total_amostras,
                confianca       = excluded.confianca,
                atualizado_em   = datetime('now')
        """, (
            grupo_key, tipo_evento, local, dia_semana, faixa_hora,
            media, desvio_padrao, freq_alta, freq_baixa,
            tendencia_media, volatilidade, total_amostras, confianca,
        ))
        await db.commit()


async def get_feature(tipo_evento: str, local: str, dia_semana: int, faixa_hora: str) -> Optional[dict]:
    grupo_key = f"{tipo_evento}:{local}:{dia_semana}:{faixa_hora}"
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM features_agregadas WHERE grupo_key = ?", (grupo_key,)
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def listar_features(tipo_evento: str = None) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if tipo_evento:
            cur = await db.execute(
                "SELECT * FROM features_agregadas WHERE tipo_evento = ? ORDER BY confianca DESC",
                (tipo_evento,),
            )
        else:
            cur = await db.execute(
                "SELECT * FROM features_agregadas ORDER BY confianca DESC"
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


# ─────────────────────────────────────────────
# OPERAÇÕES
# ─────────────────────────────────────────────

async def registrar_operacao(
    user_id: int,
    market_id: int,
    selection_id: int,
    evento: str,
    decisao: str,
    preco_entrada: float,
    amount: float,
    score: float,
    estrategia: str,
    round_opens_at: Optional[str] = None,
    learning_grupo_key: Optional[str] = None,
) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("""
            INSERT INTO operacoes
            (user_id, market_id, selection_id, evento, decisao,
             preco_entrada, amount, score, estrategia, round_opens_at, learning_grupo_key)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id, market_id, selection_id, evento, decisao,
            preco_entrada, amount, score, estrategia, round_opens_at, learning_grupo_key,
        ))
        await db.commit()
        return cur.lastrowid


async def ja_apostou_na_rodada(
    user_id: int,
    market_id: int,
    round_opens_at: str,
) -> bool:
    """Evita segunda ordem na mesma rodada (mesmo market_id reutilizado)."""
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT 1 FROM operacoes
            WHERE user_id = ? AND market_id = ? AND round_opens_at = ?
            LIMIT 1
            """,
            (user_id, market_id, round_opens_at),
        )
        return await cur.fetchone() is not None


async def resolver_operacao(op_id: int, preco_saida: float, resultado: str, lucro: float) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            UPDATE operacoes
            SET preco_saida = ?, resultado = ?, lucro = ?, resolvido_em = datetime('now')
            WHERE id = ?
        """, (preco_saida, resultado, lucro, op_id))
        await db.commit()


async def listar_operacoes(user_id: int, limite: int = 20) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("""
            SELECT * FROM operacoes
            WHERE user_id = ?
            ORDER BY criado_em DESC
            LIMIT ?
        """, (user_id, limite))
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def stats_operacoes(user_id: int) -> dict:
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN resultado = 'WIN' THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN resultado = 'LOSS' THEN 1 ELSE 0 END) as losses,
                SUM(lucro) as lucro_total,
                MIN(lucro) as max_drawdown,
                AVG(lucro) as lucro_medio
            FROM operacoes
            WHERE user_id = ? AND resultado IS NOT NULL
        """, (user_id,))
        row = await cur.fetchone()
        if not row or row[0] == 0:
            return {"total": 0, "wins": 0, "losses": 0, "taxa_acerto": 0, "lucro_total": 0}
        total, wins, losses, lucro_total, max_dd, lucro_medio = row
        taxa = (wins / total * 100) if total > 0 else 0
        return {
            "total": total,
            "wins": wins or 0,
            "losses": losses or 0,
            "taxa_acerto": round(taxa, 2),
            "lucro_total": round(lucro_total or 0, 4),
            "max_drawdown": round(max_dd or 0, 4),
            "lucro_medio": round(lucro_medio or 0, 4),
        }


async def registrar_historico_predicao_tipo(
    operacao_id: int,
    user_id: int,
    tipo_evento: str,
    market_id: int,
    titulo_mercado: str,
    slug: str,
    round_opens_at: Optional[str],
    selection_escolhida_id: int,
    label_escolhida: str,
    selection_vencedora_id: Optional[int],
    label_vencedora: Optional[str],
    score: float,
    preco_entrada: float,
    preco_saida: float,
    lucro: float,
    resultado_financeiro: str,
    acerto_predicao: str,
    metadata: dict = None,
) -> None:
    """
    Uma linha por operação resolvida: dados do evento + se a escolha do bot foi CERTO ou ERRADO.
    INSERT OR IGNORE evita duplicar se a verificação rodar duas vezes (operacao_id único).
    """
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR IGNORE INTO historico_predicoes_tipo (
                operacao_id, user_id, tipo_evento, market_id, titulo_mercado, slug,
                round_opens_at, selection_escolhida_id, label_escolhida,
                selection_vencedora_id, label_vencedora,
                score, preco_entrada, preco_saida, lucro,
                resultado_financeiro, acerto_predicao, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                operacao_id,
                user_id,
                tipo_evento,
                market_id,
                titulo_mercado,
                slug,
                round_opens_at,
                selection_escolhida_id,
                label_escolhida,
                selection_vencedora_id,
                label_vencedora,
                score,
                preco_entrada,
                preco_saida,
                lucro,
                resultado_financeiro,
                acerto_predicao,
                json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )
        await db.commit()


async def listar_historico_predicoes_tipo(
    tipo_evento: Optional[str] = None,
    limite: int = 100,
) -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if tipo_evento:
            cur = await db.execute(
                """
                SELECT h.*, u.username
                FROM historico_predicoes_tipo h
                LEFT JOIN usuarios u ON h.user_id = u.id
                WHERE h.tipo_evento = ?
                ORDER BY h.resolvido_em DESC
                LIMIT ?
                """,
                (tipo_evento, limite),
            )
        else:
            cur = await db.execute(
                """
                SELECT h.*, u.username
                FROM historico_predicoes_tipo h
                LEFT JOIN usuarios u ON h.user_id = u.id
                ORDER BY h.resolvido_em DESC
                LIMIT ?
                """,
                (limite,),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def stats_historico_predicoes_por_tipo() -> list[dict]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT tipo_evento,
                   COUNT(*) AS total,
                   SUM(CASE WHEN acerto_predicao = 'CERTO' THEN 1 ELSE 0 END) AS certos,
                   SUM(CASE WHEN acerto_predicao = 'ERRADO' THEN 1 ELSE 0 END) AS errados,
                   SUM(CASE WHEN acerto_predicao = 'INDETERMINADO' THEN 1 ELSE 0 END) AS indeterminados
            FROM historico_predicoes_tipo
            GROUP BY tipo_evento
            """
        )
        return [dict(r) for r in await cur.fetchall()]


async def upsert_abertura_registro_rodada(
    market_id: int,
    round_opens_at: Optional[str],
    tipo_evento: str,
    pergunta_evento: str,
    duracao_evento: str,
    titulo_mercado: str,
    slug: str,
    esperado_selection_id: int,
    esperado_label: str,
    esperado_score: float,
    candidatos_top_json: str,
) -> None:
    rk = (round_opens_at or "").strip() or f"_:{market_id}"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO registro_rodada_evento (
                market_id, round_opens_at, tipo_evento, pergunta_evento, duracao_evento,
                titulo_mercado, slug, esperado_selection_id, esperado_label, esperado_score,
                candidatos_top_json, status, abertura_em
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ABERTO', datetime('now'))
            ON CONFLICT(market_id, round_opens_at) DO UPDATE SET
                tipo_evento = excluded.tipo_evento,
                pergunta_evento = excluded.pergunta_evento,
                duracao_evento = excluded.duracao_evento,
                titulo_mercado = excluded.titulo_mercado,
                slug = excluded.slug,
                esperado_selection_id = excluded.esperado_selection_id,
                esperado_label = excluded.esperado_label,
                esperado_score = excluded.esperado_score,
                candidatos_top_json = excluded.candidatos_top_json,
                abertura_em = datetime('now')
            WHERE registro_rodada_evento.status = 'ABERTO'
            """,
            (
                market_id,
                rk,
                tipo_evento,
                pergunta_evento,
                duracao_evento,
                titulo_mercado,
                slug,
                esperado_selection_id,
                esperado_label,
                esperado_score,
                candidatos_top_json,
            ),
        )
        await db.commit()


async def marcar_registro_rodada_superada(market_id: int, round_opens_at: str) -> None:
    rk = (round_opens_at or "").strip() or f"_:{market_id}"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            UPDATE registro_rodada_evento SET
                status = 'FECHADO',
                fechamento_em = datetime('now'),
                acerto_modelo = 'INDETERMINADO',
                texto_comparacao = 'Nova rodada (novo opensAt) sem resolução registrada na API para a anterior.',
                resultado_label = COALESCE(resultado_label, '(rodada encerrada)')
            WHERE market_id = ? AND round_opens_at = ? AND status = 'ABERTO'
            """,
            (market_id, rk),
        )
        await db.commit()


async def fechar_registro_rodada_resolucao(
    market_id: int,
    round_opens_at: Optional[str],
    tipo_evento: str,
    pergunta_evento: str,
    duracao_evento: str,
    titulo_mercado: str,
    slug: str,
    resultado_selection_id: Optional[int],
    resultado_label: Optional[str],
) -> None:
    rk = (round_opens_at or "").strip() or f"_:{market_id}"
    res_l = resultado_label or (
        str(resultado_selection_id) if resultado_selection_id is not None else "—"
    )
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT * FROM registro_rodada_evento
            WHERE market_id = ? AND round_opens_at = ? AND status = 'ABERTO'
            """,
            (market_id, rk),
        )
        row = await cur.fetchone()
        if row:
            rowd = dict(row)
            esp_id = rowd.get("esperado_selection_id")
            esp_lab = rowd.get("esperado_label")
            pergunta = rowd.get("pergunta_evento") or pergunta_evento
            acerto = _acerto_esperado_vs_real(
                esp_id if esp_id is not None else None,
                resultado_selection_id,
            )
            esp_disp = esp_lab or (
                str(esp_id) if esp_id is not None else "(sem esperado)"
            )
            texto = f"Esperado ({pergunta}): {esp_disp} | Resultado: {res_l}"
            await db.execute(
                """
                UPDATE registro_rodada_evento SET
                    status = 'FECHADO',
                    fechamento_em = datetime('now'),
                    resultado_selection_id = ?,
                    resultado_label = ?,
                    acerto_modelo = ?,
                    texto_comparacao = ?,
                    titulo_mercado = COALESCE(NULLIF(?, ''), titulo_mercado),
                    slug = COALESCE(NULLIF(?, ''), slug)
                WHERE id = ?
                """,
                (
                    resultado_selection_id,
                    resultado_label,
                    acerto,
                    texto,
                    titulo_mercado,
                    slug,
                    rowd["id"],
                ),
            )
        else:
            texto = f"Sem registro de abertura para esta rodada | Resultado: {res_l}"
            await db.execute(
                """
                INSERT INTO registro_rodada_evento (
                    market_id, round_opens_at, tipo_evento, pergunta_evento, duracao_evento,
                    titulo_mercado, slug, status, abertura_em, fechamento_em,
                    resultado_selection_id, resultado_label, acerto_modelo, texto_comparacao
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'FECHADO', NULL, datetime('now'), ?, ?, 'INDETERMINADO', ?)
                ON CONFLICT(market_id, round_opens_at) DO NOTHING
                """,
                (
                    market_id,
                    rk,
                    tipo_evento,
                    pergunta_evento,
                    duracao_evento,
                    titulo_mercado,
                    slug,
                    resultado_selection_id,
                    resultado_label,
                    texto,
                ),
            )
        await db.commit()


async def vincular_operacao_registro_rodada(
    market_id: int,
    round_opens_at: Optional[str],
    operacao_id: int,
) -> None:
    rk = (round_opens_at or "").strip() or f"_:{market_id}"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            UPDATE registro_rodada_evento SET operacao_id = ?
            WHERE market_id = ? AND round_opens_at = ? AND status = 'ABERTO'
            """,
            (operacao_id, market_id, rk),
        )
        await db.commit()


async def listar_registro_rodada_eventos(
    tipo_evento: Optional[str] = None,
    limite: int = 150,
) -> list[dict]:
    limite = max(10, min(limite, 500))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if tipo_evento:
            cur = await db.execute(
                """
                SELECT * FROM registro_rodada_evento
                WHERE tipo_evento = ?
                ORDER BY
                    CASE WHEN status = 'ABERTO' THEN 0 ELSE 1 END,
                    COALESCE(abertura_em, fechamento_em) DESC
                LIMIT ?
                """,
                (tipo_evento, limite),
            )
        else:
            cur = await db.execute(
                """
                SELECT * FROM registro_rodada_evento
                ORDER BY
                    CASE WHEN status = 'ABERTO' THEN 0 ELSE 1 END,
                    COALESCE(abertura_em, fechamento_em) DESC
                LIMIT ?
                """,
                (limite,),
            )
        rows = [dict(r) for r in await cur.fetchall()]
    for r in rows:
        raw = r.get("candidatos_top_json")
        if raw:
            try:
                r["candidatos_top"] = json.loads(raw)
            except Exception:
                r["candidatos_top"] = []
        else:
            r["candidatos_top"] = []
    return rows


async def inserir_palpita_resultado_rodada(
    tipo_evento: str,
    market_id: int,
    *,
    round_opens_at: Optional[str] = None,
    round_closes_at: Optional[str] = None,
    resolved_at: Optional[str] = None,
    titulo_mercado: Optional[str] = None,
    slug: Optional[str] = None,
    rodovia_local: Optional[str] = None,
    opcao_mais_de_label: Optional[str] = None,
    opcao_ate_label: Optional[str] = None,
    opcao_mais_de_id: Optional[int] = None,
    opcao_ate_id: Optional[int] = None,
    contagem_final: Optional[int] = None,
    quantidade_passagens: Optional[int] = None,
    metadata_value_final: Optional[int] = None,
    resultado_selection_id: int = 0,
    resultado_label: str = "",
    api_payload_json: str = "{}",
) -> bool:
    """
    Grava resultado oficial de uma rodada (dedupe por market_id).
    Retorna True se inseriu nova linha.
    """
    if not market_id:
        return False
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT OR IGNORE INTO palpita_resultado_rodada (
                tipo_evento, market_id, round_opens_at, round_closes_at, resolved_at,
                titulo_mercado, slug, rodovia_local,
                opcao_mais_de_label, opcao_ate_label, opcao_mais_de_id, opcao_ate_id,
                contagem_final, quantidade_passagens, metadata_value_final,
                resultado_selection_id, resultado_label, api_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tipo_evento,
                int(market_id),
                round_opens_at,
                round_closes_at,
                resolved_at,
                titulo_mercado,
                slug,
                rodovia_local,
                opcao_mais_de_label,
                opcao_ate_label,
                opcao_mais_de_id,
                opcao_ate_id,
                contagem_final,
                quantidade_passagens,
                metadata_value_final,
                int(resultado_selection_id),
                resultado_label or "—",
                api_payload_json or "{}",
            ),
        )
        cur = await db.execute("SELECT changes()")
        row = await cur.fetchone()
        inserted = bool(row and row[0] and int(row[0]) > 0)
        await db.commit()
    if inserted and tipo_evento == "rua":
        await marcar_acerto_analise_apos_resultado_rua(int(market_id), int(resultado_selection_id))
    if inserted and tipo_evento == "rodovia":
        await marcar_acerto_analise_apos_resultado_rodovia(int(market_id), int(resultado_selection_id))
    if inserted and tipo_evento == "bitcoin":
        await marcar_acerto_analise_apos_resultado_bitcoin(int(market_id), int(resultado_selection_id))
    return inserted


async def upsert_palpita_resultado_mercado_aberto(
    tipo_evento: str,
    market_id: int,
    *,
    round_opens_at: Optional[str] = None,
    round_closes_at: Optional[str] = None,
    titulo_mercado: Optional[str] = None,
    slug: Optional[str] = None,
    rodovia_local: Optional[str] = None,
    opcao_mais_de_label: Optional[str] = None,
    opcao_ate_label: Optional[str] = None,
    opcao_mais_de_id: Optional[int] = None,
    opcao_ate_id: Optional[int] = None,
) -> bool:
    """
    Garante linha no SQLite assim que o mercado OPEN nasce, já com colunas Mais de / Até.
    """
    if not market_id:
        return False
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO palpita_resultado_rodada (
                tipo_evento, market_id, round_opens_at, round_closes_at,
                titulo_mercado, slug, rodovia_local,
                opcao_mais_de_label, opcao_ate_label, opcao_mais_de_id, opcao_ate_id,
                resultado_selection_id, resultado_label, api_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(market_id) DO UPDATE SET
                tipo_evento = COALESCE(excluded.tipo_evento, palpita_resultado_rodada.tipo_evento),
                round_opens_at = COALESCE(palpita_resultado_rodada.round_opens_at, excluded.round_opens_at),
                round_closes_at = COALESCE(palpita_resultado_rodada.round_closes_at, excluded.round_closes_at),
                titulo_mercado = COALESCE(palpita_resultado_rodada.titulo_mercado, excluded.titulo_mercado),
                slug = COALESCE(palpita_resultado_rodada.slug, excluded.slug),
                rodovia_local = CASE
                    WHEN excluded.rodovia_local IS NULL OR trim(excluded.rodovia_local) = '' THEN palpita_resultado_rodada.rodovia_local
                    WHEN palpita_resultado_rodada.rodovia_local IS NULL OR trim(palpita_resultado_rodada.rodovia_local) = '' THEN excluded.rodovia_local
                    WHEN lower(trim(palpita_resultado_rodada.rodovia_local)) IN ('rodovia', 'rodovia (5 minutos): quantos carros?') THEN excluded.rodovia_local
                    ELSE palpita_resultado_rodada.rodovia_local
                END,
                opcao_mais_de_label = COALESCE(palpita_resultado_rodada.opcao_mais_de_label, excluded.opcao_mais_de_label),
                opcao_ate_label = COALESCE(palpita_resultado_rodada.opcao_ate_label, excluded.opcao_ate_label),
                opcao_mais_de_id = COALESCE(palpita_resultado_rodada.opcao_mais_de_id, excluded.opcao_mais_de_id),
                opcao_ate_id = COALESCE(palpita_resultado_rodada.opcao_ate_id, excluded.opcao_ate_id)
            """,
            (
                tipo_evento,
                int(market_id),
                round_opens_at,
                round_closes_at,
                titulo_mercado,
                slug,
                rodovia_local,
                opcao_mais_de_label,
                opcao_ate_label,
                opcao_mais_de_id,
                opcao_ate_id,
                0,
                "—",
                "{}",
            ),
        )
        cur = await db.execute("SELECT changes()")
        row = await cur.fetchone()
        changed = bool(row and row[0] and int(row[0]) > 0)
        await db.commit()
    return changed


async def atualizar_palpita_resultado_resolucao_completa(
    market_id: int,
    *,
    round_opens_at: Optional[str] = None,
    round_closes_at: Optional[str] = None,
    resolved_at: Optional[str] = None,
    titulo_mercado: Optional[str] = None,
    slug: Optional[str] = None,
    rodovia_local: Optional[str] = None,
    opcao_mais_de_label: Optional[str] = None,
    opcao_ate_label: Optional[str] = None,
    opcao_mais_de_id: Optional[int] = None,
    opcao_ate_id: Optional[int] = None,
    contagem_final: Optional[int] = None,
    quantidade_passagens: Optional[int] = None,
    metadata_value_final: Optional[int] = None,
    resultado_selection_id: Optional[int] = None,
    resultado_label: Optional[str] = None,
    api_payload_json: Optional[str] = None,
) -> bool:
    """
    Quando a linha já existe (snapshot OPEN), aplica update completo ao RESOLVED.
    """
    mid = int(market_id)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            UPDATE palpita_resultado_rodada
            SET
                round_opens_at = COALESCE(?, round_opens_at),
                round_closes_at = COALESCE(?, round_closes_at),
                resolved_at = COALESCE(?, resolved_at),
                titulo_mercado = COALESCE(?, titulo_mercado),
                slug = COALESCE(?, slug),
                rodovia_local = CASE
                    WHEN ? IS NULL OR trim(?) = '' THEN rodovia_local
                    WHEN rodovia_local IS NULL OR trim(rodovia_local) = '' THEN ?
                    WHEN lower(trim(rodovia_local)) IN ('rodovia', 'rodovia (5 minutos): quantos carros?') THEN ?
                    ELSE rodovia_local
                END,
                opcao_mais_de_label = COALESCE(?, opcao_mais_de_label),
                opcao_ate_label = COALESCE(?, opcao_ate_label),
                opcao_mais_de_id = COALESCE(?, opcao_mais_de_id),
                opcao_ate_id = COALESCE(?, opcao_ate_id),
                contagem_final = COALESCE(?, contagem_final),
                quantidade_passagens = COALESCE(?, quantidade_passagens),
                metadata_value_final = COALESCE(?, metadata_value_final),
                resultado_selection_id = COALESCE(?, resultado_selection_id),
                resultado_label = COALESCE(?, resultado_label),
                api_payload_json = COALESCE(?, api_payload_json)
            WHERE market_id = ?
            """,
            (
                round_opens_at,
                round_closes_at,
                resolved_at,
                titulo_mercado,
                slug,
                rodovia_local,
                rodovia_local,
                rodovia_local,
                rodovia_local,
                opcao_mais_de_label,
                opcao_ate_label,
                opcao_mais_de_id,
                opcao_ate_id,
                contagem_final,
                quantidade_passagens,
                metadata_value_final,
                resultado_selection_id,
                resultado_label,
                api_payload_json,
                mid,
            ),
        )
        cur = await db.execute("SELECT changes()")
        row = await cur.fetchone()
        changed = bool(row and row[0] and int(row[0]) > 0)
        await db.commit()
    # Marca acerto mesmo se changes()=0 (linha já idêntica) — a análise pode ter sido inserida depois.
    rid_raw = resultado_selection_id
    try:
        rid_i = int(rid_raw) if rid_raw is not None else 0
    except (TypeError, ValueError):
        rid_i = 0
    if rid_i > 0:
        try:
            await marcar_acerto_analise_apos_resultado_rua(mid, rid_i)
        except Exception:
            pass
        try:
            await marcar_acerto_analise_apos_resultado_rodovia(mid, rid_i)
        except Exception:
            pass
        try:
            await marcar_acerto_analise_apos_resultado_bitcoin(mid, rid_i)
        except Exception:
            pass
    return changed


async def listar_market_ids_sem_metadata_value_final(limite: int = 12) -> list[int]:
    """
    Mercados com resultado já conhecido mas sem valor final do Network (`metadata.valueFinal`)
    ou sem `contagem_final` alinhada (atraso API/HTML ou gravação parcial).
    """
    limite = max(1, min(int(limite), 500))
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT market_id FROM palpita_resultado_rodada
            WHERE COALESCE(resultado_selection_id, 0) > 0
              AND (
                metadata_value_final IS NULL
                OR contagem_final IS NULL
              )
            ORDER BY criado_em DESC
            LIMIT ?
            """,
            (limite,),
        )
        rows = await cur.fetchall()
    return [int(r[0]) for r in rows]


async def listar_market_ids_resultado_incompleto(limite: int = 15) -> list[tuple[int, str]]:
    """
    Linhas em que o resultado oficial ainda não está coerente (GET /markets pode corrigir).
    """
    limite = max(1, min(int(limite), 200))
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT market_id, tipo_evento FROM palpita_resultado_rodada
            WHERE (
                (resolved_at IS NOT NULL AND COALESCE(resultado_selection_id, 0) = 0)
                OR (
                    COALESCE(resultado_selection_id, 0) > 0
                    AND (
                        resultado_label IS NULL
                        OR trim(resultado_label) = ''
                        OR resultado_label = '—'
                    )
                )
            )
            ORDER BY criado_em DESC
            LIMIT ?
            """,
            (limite,),
        )
        rows = await cur.fetchall()
    return [(int(r[0]), str(r[1] or "").strip().lower()) for r in rows]


async def listar_reparar_acertos_pendentes(limite: int = 24) -> list[tuple[int, str, int]]:
    """
    Mercados com `resultado_selection_id` gravado e linha de análise, mas `acerto_analise` ainda vazio.
    """
    limite = max(1, min(int(limite), 200))
    lim_por = max(1, (limite + 2) // 3)
    out: list[tuple[int, str, int]] = []
    async with aiosqlite.connect(DB_PATH) as db:
        for tipo, tbl in (
            ("rua", "rua_analise_previsao"),
            ("rodovia", "rodovia_analise_previsao"),
            ("bitcoin", "bitcoin_analise_previsao"),
        ):
            cur = await db.execute(
                f"""
                SELECT pr.market_id, pr.resultado_selection_id
                FROM palpita_resultado_rodada pr
                INNER JOIN {tbl} ap ON ap.market_id = pr.market_id
                WHERE pr.tipo_evento = ?
                  AND COALESCE(pr.resultado_selection_id, 0) > 0
                  AND (ap.acerto_analise IS NULL OR trim(ap.acerto_analise) = '')
                ORDER BY pr.criado_em DESC
                LIMIT ?
                """,
                (tipo, lim_por),
            )
            for r in await cur.fetchall():
                out.append((int(r[0]), tipo, int(r[1])))
    return out[:limite]


async def reparar_palpita_contagem_final_de_metadata_value_final() -> int:
    """
    Quando `metadata_value_final` já existe mas `contagem_final` ficou NULL, alinha ao mesmo número.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            UPDATE palpita_resultado_rodada
            SET contagem_final = metadata_value_final
            WHERE metadata_value_final IS NOT NULL
              AND contagem_final IS NULL
              AND COALESCE(resultado_selection_id, 0) > 0
            """
        )
        cur = await db.execute("SELECT changes()")
        row = await cur.fetchone()
        n = int(row[0]) if row and row[0] is not None else 0
        await db.commit()
    return n


async def listar_market_ids_sem_labels_opcoes(limite: int = 12) -> list[int]:
    """
    Mercados já gravados sem labels das pernas (Mais de / Até).
    """
    limite = max(1, min(int(limite), 500))
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT market_id FROM palpita_resultado_rodada
            WHERE (opcao_mais_de_label IS NULL OR trim(opcao_mais_de_label) = '')
               OR (opcao_ate_label IS NULL OR trim(opcao_ate_label) = '')
            ORDER BY criado_em DESC
            LIMIT ?
            """,
            (limite,),
        )
        rows = await cur.fetchall()
    return [int(r[0]) for r in rows]


async def atualizar_palpita_resultado_metadata_value_final(
    market_id: int,
    metadata_value_final: int,
    *,
    sincronizar_contagem_final: bool = True,
) -> bool:
    """
    Preenche o valor oficial (Network → `valueFinal`) quando chega depois do primeiro INSERT.
    Opcionalmente alinha `contagem_final` ao mesmo número.
    """
    mid = int(market_id)
    vf = int(metadata_value_final)
    async with aiosqlite.connect(DB_PATH) as db:
        if sincronizar_contagem_final:
            await db.execute(
                """
                UPDATE palpita_resultado_rodada
                SET metadata_value_final = ?,
                    contagem_final = ?
                WHERE market_id = ? AND metadata_value_final IS NULL
                """,
                (vf, vf, mid),
            )
        else:
            await db.execute(
                """
                UPDATE palpita_resultado_rodada
                SET metadata_value_final = ?
                WHERE market_id = ? AND metadata_value_final IS NULL
                """,
                (vf, mid),
            )
        cur = await db.execute("SELECT changes()")
        row = await cur.fetchone()
        changed = bool(row and row[0] and int(row[0]) > 0)
        await db.commit()
    return changed


async def atualizar_palpita_resultado_labels_opcoes(
    market_id: int,
    *,
    opcao_mais_de_label: Optional[str] = None,
    opcao_ate_label: Optional[str] = None,
    opcao_mais_de_id: Optional[int] = None,
    opcao_ate_id: Optional[int] = None,
    resultado_selection_id: Optional[int] = None,
    resultado_label: Optional[str] = None,
) -> bool:
    """
    Preenche/atualiza colunas de opções e resultado para um market já gravado.
    """
    mid = int(market_id)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        tipo_ev: Optional[str] = None
        cur_tipo = await db.execute(
            "SELECT tipo_evento FROM palpita_resultado_rodada WHERE market_id = ?",
            (mid,),
        )
        row_tipo = await cur_tipo.fetchone()
        if row_tipo:
            tipo_ev = str(row_tipo["tipo_evento"] or "").strip().lower()
        await db.execute(
            """
            UPDATE palpita_resultado_rodada
            SET
                opcao_mais_de_label = COALESCE(?, opcao_mais_de_label),
                opcao_ate_label = COALESCE(?, opcao_ate_label),
                opcao_mais_de_id = COALESCE(?, opcao_mais_de_id),
                opcao_ate_id = COALESCE(?, opcao_ate_id),
                resultado_selection_id = COALESCE(?, resultado_selection_id),
                resultado_label = COALESCE(?, resultado_label)
            WHERE market_id = ?
            """,
            (
                opcao_mais_de_label,
                opcao_ate_label,
                opcao_mais_de_id,
                opcao_ate_id,
                resultado_selection_id,
                resultado_label,
                mid,
            ),
        )
        cur = await db.execute("SELECT changes()")
        row = await cur.fetchone()
        changed = bool(row and row[0] and int(row[0]) > 0)
        await db.commit()
    rid_raw = resultado_selection_id
    try:
        rid_i = int(rid_raw) if rid_raw is not None else 0
    except (TypeError, ValueError):
        rid_i = 0
    if rid_i > 0 and tipo_ev in {"rua", "rodovia", "bitcoin"}:
        try:
            if tipo_ev == "rua":
                await marcar_acerto_analise_apos_resultado_rua(mid, rid_i)
            elif tipo_ev == "rodovia":
                await marcar_acerto_analise_apos_resultado_rodovia(mid, rid_i)
            elif tipo_ev == "bitcoin":
                await marcar_acerto_analise_apos_resultado_bitcoin(mid, rid_i)
        except Exception:
            pass
    return changed


async def listar_palpita_resultados(
    tipo_evento: Optional[str] = None,
    limite: int = 100,
) -> list[dict]:
    limite = max(1, min(int(limite), 500))
    join_sql = """
        SELECT pr.*,
               rap.acerto_analise AS analise_acerto,
               rap.esperado_lado AS analise_esperado_lado,
               rap.prob_mais_de AS analise_prob_mais_de,
               rap.prob_ate AS analise_prob_ate,
               rap.esperado_selection_id AS analise_esperado_selection_id,
               roap.acerto_analise AS rodovia_analise_acerto,
               roap.esperado_lado AS rodovia_analise_esperado_lado,
               roap.prob_mais_de AS rodovia_analise_prob_mais_de,
               roap.prob_ate AS rodovia_analise_prob_ate,
               roap.esperado_selection_id AS rodovia_analise_esperado_selection_id,
               roap.rodovia_local AS rodovia_analise_local,
               bap.acerto_analise AS bitcoin_analise_acerto,
               bap.esperado_lado AS bitcoin_analise_esperado_lado,
               bap.prob_sobe AS bitcoin_analise_prob_sobe,
               bap.prob_desce AS bitcoin_analise_prob_desce,
               bap.esperado_selection_id AS bitcoin_analise_esperado_selection_id
        FROM palpita_resultado_rodada pr
        LEFT JOIN rua_analise_previsao rap
          ON pr.market_id = rap.market_id AND pr.tipo_evento = 'rua'
        LEFT JOIN rodovia_analise_previsao roap
          ON pr.market_id = roap.market_id AND pr.tipo_evento = 'rodovia'
        LEFT JOIN bitcoin_analise_previsao bap
          ON pr.market_id = bap.market_id AND pr.tipo_evento = 'bitcoin'
    """
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if tipo_evento:
            cur = await db.execute(
                join_sql
                + """
                WHERE pr.tipo_evento = ?
                ORDER BY pr.criado_em DESC
                LIMIT ?
                """,
                (tipo_evento, limite),
            )
        else:
            cur = await db.execute(
                join_sql
                + """
                ORDER BY pr.criado_em DESC
                LIMIT ?
                """,
                (limite,),
            )
        rows_raw = [dict(r) for r in await cur.fetchall()]
    return [_normalizar_linha_hub_palpita(r) for r in rows_raw]


def _normalizar_linha_hub_palpita(row: dict) -> dict:
    """
    Garante chaves usadas na grelha do hub (Data/Hora/Mercado/Abre/Fecha/Mais de/Até/Resultado/Acertos):
    preenche `criado_em` a partir de abertura/resolução quando em falta e evita NULL nas etiquetas.
    """
    out = dict(row)
    ce = out.get("criado_em")
    if ce is None or (isinstance(ce, str) and not str(ce).strip()):
        ro = out.get("round_opens_at") or out.get("resolved_at")
        if ro:
            out["criado_em"] = ro
    for k in ("opcao_mais_de_label", "opcao_ate_label"):
        v = out.get(k)
        if v is None or (isinstance(v, str) and not str(v).strip()):
            out[k] = "—"
    rl = out.get("resultado_label")
    rid = int(out.get("resultado_selection_id") or 0)
    md_id = int(out.get("opcao_mais_de_id") or 0)
    at_id = int(out.get("opcao_ate_id") or 0)
    md_lbl = str(out.get("opcao_mais_de_label") or "").strip()
    at_lbl = str(out.get("opcao_ate_label") or "").strip()
    rl_txt = str(rl or "").strip()
    rl_invalido = (
        not rl_txt
        or rl_txt == "—"
        or rl_txt == "�"
    )
    if rl_invalido and rid > 0:
        if md_id > 0 and rid == md_id and md_lbl and md_lbl != "—":
            out["resultado_label"] = md_lbl
        elif at_id > 0 and rid == at_id and at_lbl and at_lbl != "—":
            out["resultado_label"] = at_lbl
        else:
            out["resultado_label"] = "—"
    elif rl_invalido:
        out["resultado_label"] = "—"
    return out


async def apagar_todos_dados_rua() -> dict[str, Any]:
    """
    Remove dados de Rua do SQLite, mantendo o registo mais recente em `palpita_resultado_rodada`
    (e linhas associadas ao mesmo `market_id`) para evitar estado vazio / bugs no hub.
    """
    res = await apagar_todos_dados_tipo_evento("rua")
    out: dict[str, Any] = {
        "palpita_resultado_rodada_rua": int(res.get("palpita_resultado_rodada") or 0),
        "rua_analise_previsao": int(res.get("rua_analise_previsao") or 0),
        "historico_eventos_rua": int(res.get("historico_eventos") or 0),
        "features_agregadas_rua": int(res.get("features_agregadas") or 0),
        "historico_predicoes_tipo_rua": int(res.get("historico_predicoes_tipo") or 0),
        "operacoes_evento_rua": int(res.get("operacoes_evento") or 0),
        "total": int(res.get("total") or 0),
    }
    if res.get("preservado_palpita_row_id") is not None:
        out["preservado_palpita_row_id"] = res["preservado_palpita_row_id"]
    if res.get("preservado_market_id") is not None:
        out["preservado_market_id"] = res["preservado_market_id"]
    return out


async def apagar_todos_dados_tipo_evento(tipo_evento: str) -> dict[str, Any]:
    """
    Remove dados de um tipo de evento no SQLite.

    Mantém **sempre** o registo mais recente em `palpita_resultado_rodada` (por datas de
    resolução/abertura/criação e `id`), e as linhas noutras tabelas que partilham o mesmo
    `market_id`. Assim o hub não fica sem âncora oficial após o reset.

    `features_agregadas` do tipo é sempre limpo (agregados, não por mercado).
    """
    tipo = str(tipo_evento or "").strip().lower()
    if tipo not in {"rua", "bitcoin", "rodovia"}:
        raise ValueError("tipo_evento inválido")

    out: dict[str, Any] = {
        "palpita_resultado_rodada": 0,
        "historico_eventos": 0,
        "features_agregadas": 0,
        "historico_predicoes_tipo": 0,
        "operacoes_evento": 0,
        "rua_analise_previsao": 0,
        "rodovia_analise_previsao": 0,
        "bitcoin_analise_previsao": 0,
        "total": 0,
        "preservado_palpita_row_id": None,
        "preservado_market_id": None,
    }
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            SELECT id, market_id FROM palpita_resultado_rodada
            WHERE tipo_evento = ?
            ORDER BY
              coalesce(
                nullif(trim(resolved_at), ''),
                nullif(trim(round_closes_at), ''),
                nullif(trim(round_opens_at), ''),
                trim(coalesce(criado_em, ''))
              ) DESC,
              id DESC
            LIMIT 1
            """,
            (tipo,),
        )
        keep_row = await cur.fetchone()
        keep_pid: Optional[int] = None
        keep_mid: Optional[int] = None
        if keep_row is not None:
            try:
                keep_pid = int(keep_row[0])
                keep_mid = int(keep_row[1])
            except (TypeError, ValueError):
                keep_pid, keep_mid = None, None

        if keep_pid is not None and keep_mid is not None:
            out["preservado_palpita_row_id"] = keep_pid
            out["preservado_market_id"] = keep_mid
            await db.execute(
                "DELETE FROM palpita_resultado_rodada WHERE tipo_evento = ? AND id != ?",
                (tipo, keep_pid),
            )
        else:
            await db.execute("DELETE FROM palpita_resultado_rodada WHERE tipo_evento = ?", (tipo,))
        cur = await db.execute("SELECT changes()")
        out["palpita_resultado_rodada"] = int((await cur.fetchone() or [0])[0] or 0)

        if keep_mid is not None:
            await db.execute(
                "DELETE FROM historico_eventos WHERE tipo_evento = ? AND IFNULL(market_id, -1) != ?",
                (tipo, keep_mid),
            )
        else:
            await db.execute("DELETE FROM historico_eventos WHERE tipo_evento = ?", (tipo,))
        cur = await db.execute("SELECT changes()")
        out["historico_eventos"] = int((await cur.fetchone() or [0])[0] or 0)

        await db.execute("DELETE FROM features_agregadas WHERE tipo_evento = ?", (tipo,))
        cur = await db.execute("SELECT changes()")
        out["features_agregadas"] = int((await cur.fetchone() or [0])[0] or 0)

        if keep_mid is not None:
            await db.execute(
                "DELETE FROM historico_predicoes_tipo WHERE tipo_evento = ? AND IFNULL(market_id, -1) != ?",
                (tipo, keep_mid),
            )
        else:
            await db.execute("DELETE FROM historico_predicoes_tipo WHERE tipo_evento = ?", (tipo,))
        cur = await db.execute("SELECT changes()")
        out["historico_predicoes_tipo"] = int((await cur.fetchone() or [0])[0] or 0)

        if keep_mid is not None:
            await db.execute(
                "DELETE FROM operacoes WHERE lower(trim(coalesce(evento,''))) = ? AND IFNULL(market_id, -1) != ?",
                (tipo, keep_mid),
            )
        else:
            await db.execute("DELETE FROM operacoes WHERE lower(trim(coalesce(evento,''))) = ?", (tipo,))
        cur = await db.execute("SELECT changes()")
        out["operacoes_evento"] = int((await cur.fetchone() or [0])[0] or 0)

        if tipo == "rua":
            if keep_mid is not None:
                await db.execute(
                    "DELETE FROM rua_analise_previsao WHERE market_id != ?", (keep_mid,)
                )
            else:
                await db.execute("DELETE FROM rua_analise_previsao")
            cur = await db.execute("SELECT changes()")
            out["rua_analise_previsao"] = int((await cur.fetchone() or [0])[0] or 0)
        if tipo == "rodovia":
            if keep_mid is not None:
                await db.execute(
                    "DELETE FROM rodovia_analise_previsao WHERE market_id != ?", (keep_mid,)
                )
            else:
                await db.execute("DELETE FROM rodovia_analise_previsao")
            cur = await db.execute("SELECT changes()")
            out["rodovia_analise_previsao"] = int((await cur.fetchone() or [0])[0] or 0)
        if tipo == "bitcoin":
            if keep_mid is not None:
                await db.execute(
                    "DELETE FROM bitcoin_analise_previsao WHERE market_id != ?", (keep_mid,)
                )
            else:
                await db.execute("DELETE FROM bitcoin_analise_previsao")
            cur = await db.execute("SELECT changes()")
            out["bitcoin_analise_previsao"] = int((await cur.fetchone() or [0])[0] or 0)

        await db.commit()
    out["total"] = int(
        sum(
            int(v)
            for k, v in out.items()
            if k
            not in (
                "total",
                "preservado_palpita_row_id",
                "preservado_market_id",
            )
            and isinstance(v, int)
        )
    )
    return out


# ─────────────────────────────────────────────
# APRENDIZAGEM DE ESTRATÉGIAS (HUB — ANÁLISE REAL)
# ─────────────────────────────────────────────


async def calcular_contagens_estrategias_hub() -> dict[str, dict[str, dict[str, int]]]:
    """Agrupa CERTO/ERRADO por chave derivada do payload (Rua/Rodovia/Bitcoin)."""
    from strategy_learning import extrair_chave_estrategia

    out: dict[str, dict[str, dict[str, int]]] = {"rua": {}, "rodovia": {}, "bitcoin": {}}
    tabelas = [
        ("rua", "rua_analise_previsao"),
        ("rodovia", "rodovia_analise_previsao"),
        ("bitcoin", "bitcoin_analise_previsao"),
    ]
    for tipo, tabela in tabelas:
        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                f"""
                SELECT payload_json, acerto_analise FROM {tabela}
                WHERE acerto_analise IN ('CERTO', 'ERRADO')
                  AND payload_json IS NOT NULL
                  AND length(trim(payload_json)) > 2
                """
            )
            rows = await cur.fetchall()
        for r in rows:
            key = extrair_chave_estrategia(tipo, r["payload_json"])
            b = out[tipo].setdefault(key, {"certos": 0, "erros": 0})
            if r["acerto_analise"] == "CERTO":
                b["certos"] += 1
            else:
                b["erros"] += 1
    return out


async def listar_preferencias_estrategia_hub() -> dict[str, dict[str, Any]]:
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT tipo_evento, chave, taxa, n_amostras, atualizado_em FROM hub_preferencia_estrategia"
        )
        rows = [dict(r) for r in await cur.fetchall()]
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        out[str(r["tipo_evento"])] = {
            "chave": r["chave"],
            "taxa": float(r["taxa"] or 0),
            "n_amostras": int(r["n_amostras"] or 0),
            "atualizado_em": r["atualizado_em"],
        }
    return out


async def obter_preferencia_estrategia_hub(tipo_evento: str) -> Optional[dict[str, Any]]:
    tipo_evento = (tipo_evento or "").strip().lower()
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT tipo_evento, chave, taxa, n_amostras, atualizado_em FROM hub_preferencia_estrategia WHERE tipo_evento = ?",
            (tipo_evento,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        r = dict(row)
        return {
            "tipo_evento": r["tipo_evento"],
            "chave": r["chave"],
            "taxa": float(r["taxa"] or 0),
            "n_amostras": int(r["n_amostras"] or 0),
            "atualizado_em": r["atualizado_em"],
        }


async def definir_preferencia_estrategia_hub(
    tipo_evento: str,
    chave: str,
    taxa: float,
    n_amostras: int,
) -> None:
    tipo_evento = (tipo_evento or "").strip().lower()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO hub_preferencia_estrategia (tipo_evento, chave, taxa, n_amostras, atualizado_em)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(tipo_evento) DO UPDATE SET
                chave = excluded.chave,
                taxa = excluded.taxa,
                n_amostras = excluded.n_amostras,
                atualizado_em = datetime('now')
            """,
            (tipo_evento, chave, float(taxa), int(n_amostras)),
        )
        await db.commit()


async def resumo_aprendizagem_hub(min_amostras: int = 5) -> dict[str, Any]:
    from strategy_learning import melhor_estrategia, taxa_por_chave

    contagens = await calcular_contagens_estrategias_hub()
    prefs = await listar_preferencias_estrategia_hub()
    detalhe: dict[str, Any] = {}
    for tipo in ("rua", "rodovia", "bitcoin"):
        cont = contagens.get(tipo) or {}
        rows = taxa_por_chave(cont)
        best_k, best_t, best_n = melhor_estrategia(cont, min_amostras)
        melhor: dict[str, Any]
        if best_k:
            melhor = {
                "chave": best_k,
                "taxa_pct": round(best_t * 100.0, 2),
                "n": best_n,
            }
        else:
            melhor = {
                "chave": None,
                "motivo": "amostras_insuficientes",
                "min_requerido": min_amostras,
            }
        detalhe[tipo] = {
            "por_chave": rows,
            "melhor_candidato": melhor,
            "preferencia_gravada": prefs.get(tipo),
        }
    return {
        "min_amostras": min_amostras,
        "detalhe": detalhe,
        "contagens_brutas": contagens,
    }


async def listar_analises_resolvidas_lab(tipo_evento: str, limite: int = 400) -> list[dict[str, Any]]:
    """
    Linhas com análise + resultado oficial (para laboratório offline).
    Inclui payload_json e ids de opções para simulação contrafactual.
    """
    tipo_evento = (tipo_evento or "").strip().lower()
    tab = {
        "rua": "rua_analise_previsao",
        "rodovia": "rodovia_analise_previsao",
        "bitcoin": "bitcoin_analise_previsao",
    }.get(tipo_evento)
    if not tab:
        return []
    lim = max(10, min(int(limite), 1200))
    sql = f"""
        SELECT a.market_id, a.payload_json, a.acerto_analise, a.esperado_selection_id,
               p.resultado_selection_id, p.opcao_mais_de_id, p.opcao_ate_id, p.round_opens_at
        FROM {tab} a
        INNER JOIN palpita_resultado_rodada p
          ON p.market_id = a.market_id AND p.tipo_evento = ?
        WHERE a.acerto_analise IN ('CERTO', 'ERRADO')
          AND a.payload_json IS NOT NULL
          AND length(trim(a.payload_json)) > 2
        ORDER BY a.rowid DESC
        LIMIT ?
    """
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(sql, (tipo_evento, lim))
        rows = await cur.fetchall()
        return [dict(r) for r in rows]


async def aplicar_melhores_estrategias_hub(min_amostras: int = 5) -> dict[str, Any]:
    from strategy_learning import melhor_estrategia, taxa_por_chave

    contagens = await calcular_contagens_estrategias_hub()
    aplicado: dict[str, Any] = {}
    detalhe: dict[str, Any] = {}
    for tipo in ("rua", "rodovia", "bitcoin"):
        cont = contagens.get(tipo) or {}
        rows = taxa_por_chave(cont)
        best_k, best_t, best_n = melhor_estrategia(cont, min_amostras)
        detalhe[tipo] = {"por_chave": rows, "melhor": None}
        if best_k:
            await definir_preferencia_estrategia_hub(tipo, best_k, best_t, best_n)
            aplicado[tipo] = {
                "chave": best_k,
                "taxa_pct": round(best_t * 100.0, 2),
                "n": best_n,
            }
            detalhe[tipo]["melhor"] = aplicado[tipo]
        else:
            aplicado[tipo] = {
                "chave": None,
                "motivo": "amostras_insuficientes",
                "min_requerido": min_amostras,
            }
            detalhe[tipo]["melhor"] = aplicado[tipo]
    return {"ok": True, "aplicado": aplicado, "detalhe": detalhe, "min_amostras": min_amostras}


# ─────────────────────────────────────────────
# PESOS DE ESTRATÉGIAS
# ─────────────────────────────────────────────

async def get_pesos() -> dict[str, float]:
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("SELECT estrategia, peso FROM pesos_estrategias")
        rows = await cur.fetchall()
        return {r[0]: r[1] for r in rows}


async def ajustar_peso(estrategia: str, ganhou: bool) -> None:
    """Reforço positivo/negativo no peso da estratégia."""
    delta = 0.05 if ganhou else -0.03
    async with aiosqlite.connect(DB_PATH) as db:
        # Clamp entre 0.1 e 3.0
        await db.execute("""
            UPDATE pesos_estrategias
            SET
                peso = MAX(0.1, MIN(3.0, peso + ?)),
                acertos = acertos + ?,
                erros   = erros   + ?,
                atualizado_em = datetime('now')
            WHERE estrategia = ?
        """, (delta, 1 if ganhou else 0, 0 if ganhou else 1, estrategia))
        await db.commit()


async def substituir_optimizer_dimensao_stats(
    linhas: list[dict[str, Any]],
) -> None:
    """
    Persiste agregados do otimizador (apaga e reinsere o lote atual).
    `linhas`: mercado, dimensao, dim_valor, acertos, erros, metadata_json opcional.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM optimizer_dimensao_stats")
        for row in linhas:
            mercado = str(row.get("mercado") or "").strip()
            dim = str(row.get("dimensao") or "").strip()
            dval = str(row.get("dim_valor") or "").strip()
            if not mercado or not dim:
                continue
            ac = int(row.get("acertos") or 0)
            er = int(row.get("erros") or 0)
            n = ac + er
            taxa = (ac / n) if n > 0 else None
            meta = row.get("metadata_json")
            if isinstance(meta, dict):
                meta_txt = json.dumps(meta, ensure_ascii=False)
            else:
                meta_txt = str(meta or "{}")
            await db.execute(
                """
                INSERT INTO optimizer_dimensao_stats (
                    mercado, dimensao, dim_valor, acertos, erros, taxa_acerto, metadata_json, atualizado_em
                ) VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (mercado, dim, dval, ac, er, taxa, meta_txt),
            )
        await db.commit()


async def substituir_learning_grupo_opt_analise(
    mappings: dict[str, tuple[int, int]],
) -> None:
    """
    Substitui apenas chaves `opt_analise|...` em learning_grupo_stats (histórico de análises do hub).
    Não altera chaves usadas por operações reais.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "DELETE FROM learning_grupo_stats WHERE grupo_key LIKE 'opt_analise|%'"
        )
        for gk, (acertos, erros) in mappings.items():
            if not gk or not str(gk).startswith("opt_analise|"):
                continue
            ac = max(0, int(acertos))
            er = max(0, int(erros))
            fator = _fator_from_counts(ac, er)
            await db.execute(
                """
                INSERT INTO learning_grupo_stats (grupo_key, acertos, erros, fator, atualizado_em)
                VALUES (?, ?, ?, ?, datetime('now'))
                """,
                (gk, ac, er, fator),
            )
        await db.commit()


async def upsert_pesos_hub_por_chaves(
    pesos_por_estrategia: dict[str, tuple[float, int, int]],
    *,
    peso_min: float = 0.12,
    peso_max: float = 2.6,
) -> None:
    """
    Cria/atualiza linhas em pesos_estrategias para chaves `hub:{tipo}:...` derivadas do desempenho.
    tupla: (peso, acertos, erros) para auditoria nas colunas acertos/erros.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        for nome, (peso, ac, er) in pesos_por_estrategia.items():
            nome = str(nome or "").strip()
            if not nome.startswith("hub:"):
                continue
            p = max(peso_min, min(peso_max, float(peso)))
            await db.execute(
                """
                INSERT INTO pesos_estrategias (estrategia, peso, acertos, erros, atualizado_em)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(estrategia) DO UPDATE SET
                    peso = excluded.peso,
                    acertos = excluded.acertos,
                    erros = excluded.erros,
                    atualizado_em = datetime('now')
                """,
                (nome, p, int(ac), int(er)),
            )
        await db.commit()


# ─────────────────────────────────────────────
# HUB CHAT (MEMÓRIA PERSISTENTE)
# ─────────────────────────────────────────────

async def hub_chat_upsert_sessao(
    session_id: str,
    *,
    titulo: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    sid = (session_id or "").strip()
    if not sid:
        return
    meta_txt = json.dumps(metadata or {}, ensure_ascii=False)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO hub_chat_sessoes(session_id, titulo, metadata, criado_em, atualizado_em)
            VALUES (?, ?, ?, datetime('now'), datetime('now'))
            ON CONFLICT(session_id) DO UPDATE SET
              titulo=COALESCE(excluded.titulo, hub_chat_sessoes.titulo),
              metadata=excluded.metadata,
              atualizado_em=datetime('now')
            """,
            (sid, (titulo or None), meta_txt),
        )
        await db.commit()


async def hub_chat_salvar_mensagem(session_id: str, role: str, content: str) -> None:
    sid = (session_id or "").strip()
    txt = (content or "").strip()
    rl = (role or "user").strip().lower()
    if not sid or not txt:
        return
    if rl not in {"system", "user", "assistant"}:
        rl = "user"
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO hub_chat_sessoes(session_id, criado_em, atualizado_em)
            VALUES (?, datetime('now'), datetime('now'))
            ON CONFLICT(session_id) DO UPDATE SET atualizado_em=datetime('now')
            """,
            (sid,),
        )
        await db.execute(
            """
            INSERT INTO hub_chat_mensagens(session_id, role, content, criado_em)
            VALUES (?, ?, ?, datetime('now'))
            """,
            (sid, rl, txt),
        )
        await db.execute(
            "UPDATE hub_chat_sessoes SET atualizado_em=datetime('now') WHERE session_id = ?",
            (sid,),
        )
        await db.commit()


async def hub_chat_listar_mensagens(session_id: str, limite: int = 80) -> list[dict[str, Any]]:
    sid = (session_id or "").strip()
    if not sid:
        return []
    lim = max(1, min(int(limite), 300))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT id, session_id, role, content, criado_em
            FROM hub_chat_mensagens
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (sid, lim),
        )
        rows = [dict(r) for r in await cur.fetchall()]
        rows.reverse()
        return rows


async def hub_chat_listar_sessoes(limite: int = 80) -> list[dict[str, Any]]:
    lim = max(1, min(int(limite), 300))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT
              s.session_id,
              COALESCE(
                NULLIF(trim(s.titulo), ''),
                (
                  SELECT substr(trim(m.content), 1, 140)
                  FROM hub_chat_mensagens m
                  WHERE m.session_id = s.session_id
                    AND m.role = 'user'
                    AND length(trim(m.content)) > 0
                  ORDER BY m.id ASC
                  LIMIT 1
                )
              ) AS titulo,
              s.metadata,
              s.criado_em,
              s.atualizado_em
            FROM hub_chat_sessoes s
            ORDER BY s.atualizado_em DESC
            LIMIT ?
            """,
            (lim,),
        )
        rows = [dict(r) for r in await cur.fetchall()]
        out: list[dict[str, Any]] = []
        for r in rows:
            meta = r.get("metadata")
            try:
                r["metadata"] = json.loads(meta) if isinstance(meta, str) and meta else {}
            except Exception:
                r["metadata"] = {}
            out.append(r)
        return out


async def hub_chat_obter_sessao(session_id: str) -> Optional[dict[str, Any]]:
    sid = (session_id or "").strip()
    if not sid:
        return None
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT session_id, titulo, metadata, criado_em, atualizado_em
            FROM hub_chat_sessoes
            WHERE session_id = ?
            LIMIT 1
            """,
            (sid,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        r = dict(row)
        meta = r.get("metadata")
        try:
            r["metadata"] = json.loads(meta) if isinstance(meta, str) and meta else {}
        except Exception:
            r["metadata"] = {}
        return r


async def hub_chat_apagar_sessao(session_id: str) -> bool:
    sid = (session_id or "").strip()
    if not sid:
        return False
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM hub_chat_memoria_anexos WHERE session_id = ?", (sid,))
        cur = await db.execute("DELETE FROM hub_chat_sessoes WHERE session_id = ?", (sid,))
        await db.commit()
        return int(cur.rowcount or 0) > 0


async def hub_chat_listar_mensagens_recentes(limite: int = 180) -> list[dict[str, Any]]:
    """Mensagens mais recentes do hub chat (todas as sessões), em ordem cronológica."""
    lim = max(10, min(int(limite), 800))
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT id, session_id, role, content, criado_em
            FROM hub_chat_mensagens
            ORDER BY id DESC
            LIMIT ?
            """,
            (lim,),
        )
        rows = [dict(r) for r in await cur.fetchall()]
        rows.reverse()
        return rows


async def hub_chat_memoria_anexar(
    *,
    content: str,
    session_id: Optional[str] = None,
    titulo: Optional[str] = None,
    tags: Optional[str] = None,
) -> int:
    txt = (content or "").strip()
    sid = (session_id or "").strip() or None
    ttl = (titulo or "").strip() or None
    tg = (tags or "").strip()
    if not txt:
        return 0
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            INSERT INTO hub_chat_memoria_anexos(session_id, titulo, content, tags, criado_em)
            VALUES (?, ?, ?, ?, datetime('now'))
            """,
            (sid, ttl, txt, tg),
        )
        await db.commit()
        return int(cur.lastrowid or 0)


async def hub_chat_memoria_listar(
    *,
    limite: int = 120,
    session_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    lim = max(1, min(int(limite), 500))
    sid = (session_id or "").strip()
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if sid:
            cur = await db.execute(
                """
                SELECT id, session_id, titulo, content, tags, criado_em
                FROM hub_chat_memoria_anexos
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (sid, lim),
            )
        else:
            cur = await db.execute(
                """
                SELECT id, session_id, titulo, content, tags, criado_em
                FROM hub_chat_memoria_anexos
                ORDER BY id DESC
                LIMIT ?
                """,
                (lim,),
            )
        rows = [dict(r) for r in await cur.fetchall()]
        rows.reverse()
        return rows


async def hub_tz_get(alias_norm: str) -> Optional[dict[str, Any]]:
    a = (alias_norm or "").strip().lower()
    if not a:
        return None
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            """
            SELECT alias_norm, alias_label, timezone_id, fonte, atualizado_em
            FROM hub_timezone_aprendizado
            WHERE alias_norm = ?
            """,
            (a,),
        )
        row = await cur.fetchone()
        return dict(row) if row else None


async def hub_tz_upsert(alias_norm: str, timezone_id: str, *, alias_label: Optional[str] = None, fonte: str = "auto") -> None:
    a = (alias_norm or "").strip().lower()
    tz = (timezone_id or "").strip()
    if not a or not tz:
        return
    lbl = (alias_label or "").strip() or a
    src = (fonte or "auto").strip()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO hub_timezone_aprendizado(alias_norm, alias_label, timezone_id, fonte, atualizado_em)
            VALUES (?, ?, ?, ?, datetime('now'))
            ON CONFLICT(alias_norm) DO UPDATE SET
              alias_label=excluded.alias_label,
              timezone_id=excluded.timezone_id,
              fonte=excluded.fonte,
              atualizado_em=datetime('now')
            """,
            (a, lbl, tz, src),
        )
        await db.commit()


async def hub_ia_dataset_adicionar(
    *,
    input_text: str,
    output_ideal: str,
    session_id: Optional[str] = None,
    tags: Optional[str] = None,
) -> int:
    inp = (input_text or "").strip()
    out = (output_ideal or "").strip()
    sid = (session_id or "").strip() or None
    tg = (tags or "").strip()
    if not inp or not out:
        return 0
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            """
            INSERT INTO hub_ia_dataset(session_id, input_text, output_ideal, tags, criado_em)
            VALUES (?, ?, ?, ?, datetime('now'))
            """,
            (sid, inp, out, tg),
        )
        await db.commit()
        return int(cur.lastrowid or 0)


async def hub_ia_dataset_listar(*, limite: int = 120, session_id: Optional[str] = None) -> list[dict[str, Any]]:
    lim = max(1, min(int(limite), 500))
    sid = (session_id or "").strip()
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if sid:
            cur = await db.execute(
                """
                SELECT id, session_id, input_text, output_ideal, tags, criado_em
                FROM hub_ia_dataset
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (sid, lim),
            )
        else:
            cur = await db.execute(
                """
                SELECT id, session_id, input_text, output_ideal, tags, criado_em
                FROM hub_ia_dataset
                ORDER BY id DESC
                LIMIT ?
                """,
                (lim,),
            )
        rows = [dict(r) for r in await cur.fetchall()]
        rows.reverse()
        return rows
