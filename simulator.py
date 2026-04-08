"""
simulator.py — Gerador de dados sintéticos para os últimos N dias.
Versão vetorizada com numpy — gera 100k+ eventos em segundos.
"""

import numpy as np
import asyncio
import aiosqlite
import logging
from datetime import datetime, timedelta, timezone
import database as db

logger = logging.getLogger(__name__)

RNG = np.random.default_rng(42)

LOCAIS = {
    "rodovia": ["BR-101_KM200", "BR-101_KM350", "Via_Expressa_Sul", "Via_Expressa_Norte"],
    "rua":     ["Av_Beira_Mar", "R_Felipe_Schmidt", "Av_Hercilio_Luz", "Av_Mauro_Ramos"],
    "bitcoin": ["BTC_USDT_MAIN", "BTC_BRL_MAIN"],
}
MARKET_IDS    = {"rodovia": [1,2,3,4],   "rua": [5,6,7,8],   "bitcoin": [9,10]}
SELECTION_IDS = {"rodovia": [100,101,102,103], "rua": [104,105,106,107], "bitcoin": [108,109]}


def _rodovia_serie(timestamps: list[datetime]) -> np.ndarray:
    """Gera série de preços de rodovia com padrão de rush."""
    n = len(timestamps)
    horas = np.array([t.hour for t in timestamps], dtype=float)
    # Pico manhã (07-09h) e tarde (17-19h)
    pico_m = np.exp(-0.5 * ((horas - 8.0) / 1.0) ** 2) * 0.30
    pico_t = np.exp(-0.5 * ((horas - 18.0) / 1.0) ** 2) * 0.28
    base = 0.38 + pico_m + pico_t
    ruido = RNG.normal(0, 0.04, n)
    return np.clip(base + ruido, 0.02, 0.97)


def _rua_serie(timestamps: list[datetime]) -> np.ndarray:
    """
    Caminhada com reversão à média (Ornstein-Uhlenbeck simplificado).
    Gera series com freq_alta ~0.45-0.55 e padrões detectáveis por horário.
    """
    n = len(timestamps)
    dias  = np.array([t.weekday() for t in timestamps], dtype=float)
    horas = np.array([t.hour for t in timestamps], dtype=float)

    # Média alvo varia por hora do dia (dias úteis)
    mu_base = 0.50
    mu_hora = np.where((dias < 5) & (horas >= 9) & (horas <= 12), 0.58,
              np.where((dias < 5) & (horas >= 13) & (horas <= 17), 0.55,
              np.where((dias < 5) & (horas >= 18) & (horas <= 20), 0.52,
              0.45)))  # madrugada / fds: mais baixo

    theta = 0.15  # velocidade de reversão
    sigma = 0.03  # volatilidade
    vals = np.empty(n)
    vals[0] = mu_hora[0]
    noise = RNG.normal(0, sigma, n)
    for i in range(1, n):
        vals[i] = vals[i-1] + theta * (mu_hora[i] - vals[i-1]) + noise[i]
    return np.clip(vals, 0.02, 0.97)


def _bitcoin_serie(timestamps: list[datetime]) -> np.ndarray:
    """
    Série de bitcoin com regime-switching (alta/baixa de 2-4h).
    Gera tendências persistentes que os indicadores técnicos conseguem detectar.
    Cada regime tem drift de 0.003/tick ± ruído de 0.015.
    """
    n = len(timestamps)
    vals = np.empty(n)
    vals[0] = 0.50
    regime = 1  # 1=alta, -1=baixa
    ticks_no_regime = 0
    # Duração aleatória de regime: 24-48 ticks = 2-4 horas (5min/tick)
    regime_duracao = int(RNG.uniform(24, 48))
    ruido = RNG.normal(0, 0.015, n)
    for i in range(1, n):
        ticks_no_regime += 1
        if ticks_no_regime >= regime_duracao:
            regime = regime if RNG.random() > 0.4 else -regime
            ticks_no_regime = 0
            regime_duracao = int(RNG.uniform(24, 48))
        # Mean-reversion suave para evitar colar nos extremos
        center_pull = (0.50 - vals[i-1]) * 0.02
        drift = regime * 0.003 + center_pull
        vals[i] = vals[i-1] + drift + ruido[i]
    return np.clip(vals, 0.15, 0.85)  # range mais central para dados sintéticos


_GERADORES = {"rodovia": _rodovia_serie, "rua": _rua_serie, "bitcoin": _bitcoin_serie}


async def gerar_historico_sintetico(dias: int = 30, intervalo_min: int = 5) -> int:
    """
    Gera dados sintéticos para os últimos `dias` dias com granularidade `intervalo_min`.
    Usa inserção em batch (executemany) — muito mais rápido que insert por linha.
    Retorna total de registros inseridos.
    """
    logger.info(f"Gerando histórico sintético: {dias} dias, intervalo {intervalo_min}min...")

    agora = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    inicio = agora - timedelta(days=dias)

    # Gera lista de timestamps
    n_ticks = int((agora - inicio).total_seconds() / (intervalo_min * 60)) + 1
    timestamps = [inicio + timedelta(minutes=i * intervalo_min) for i in range(n_ticks)]

    total_inserido = 0

    for tipo, locais in LOCAIS.items():
        gerador = _GERADORES[tipo]
        mids = MARKET_IDS[tipo]
        sids = SELECTION_IDS[tipo]

        for i, local in enumerate(locais):
            serie = gerador(timestamps)
            mid = mids[i % len(mids)]
            sid = sids[i % len(sids)]

            rows = []
            for j, ts in enumerate(timestamps):
                val = float(serie[j])
                rows.append((
                    tipo, mid, sid, local,
                    ts.isoformat(),
                    val,
                    ts.weekday(),
                    ts.hour,
                    ts.minute,
                    '{"sintetico":true}',
                ))

            async with aiosqlite.connect(db.DB_PATH) as conn:
                await conn.executemany("""
                    INSERT INTO historico_eventos
                    (tipo_evento, market_id, selection_id, local, timestamp,
                     valor, dia_semana, hora, minuto, metadata)
                    VALUES (?,?,?,?,?,?,?,?,?,?)
                """, rows)
                await conn.commit()

            total_inserido += len(rows)
            logger.debug(f"  {tipo}/{local}: {len(rows)} eventos")

    logger.info(f"Histórico sintético gerado: {total_inserido:,} registros.")
    return total_inserido


async def popular_se_vazio() -> bool:
    """Verifica se há dados; se não houver, gera dados sintéticos + reconstrói features."""
    async with aiosqlite.connect(db.DB_PATH) as conn:
        cur = await conn.execute("SELECT COUNT(*) FROM historico_eventos")
        (count,) = await cur.fetchone()

    if count < 5000:
        logger.info("Banco insuficiente — gerando histórico sintético (30 dias, 5min)...")
        await gerar_historico_sintetico(dias=30, intervalo_min=5)
        await _rebuild_features_fast()
        return True
    return False


async def _rebuild_features_fast():
    """Reconstrói features em batch após geração de dados sintéticos."""
    import numpy as np
    from learning_engine import _faixa_hora

    async with aiosqlite.connect(db.DB_PATH) as conn:
        cur = await conn.execute("""
            SELECT tipo_evento, local, dia_semana, hora, minuto, valor
            FROM historico_eventos
            WHERE timestamp >= datetime('now', '-30 days')
              AND valor IS NOT NULL
            ORDER BY tipo_evento, local, dia_semana, hora, timestamp
        """)
        all_rows = await conn.fetchall() if False else await cur.fetchall()

    grupos: dict[tuple, dict] = {}
    for tipo, local, dia, hora, minuto, val in all_rows:
        k = (tipo, local, int(dia), int(hora))
        grupos.setdefault(k, {"vals": [], "minutos": set()})
        grupos[k]["vals"].append(float(val))
        grupos[k]["minutos"].add(int(minuto))

    inserts = []
    for (tipo, local, dia, hora), g in grupos.items():
        vals = g["vals"]
        if len(vals) < 3:
            continue
        arr = np.array(vals, dtype=float)
        media = float(np.mean(arr))
        desvio = float(np.std(arr))
        diffs = np.diff(arr)
        fa = float(np.sum(diffs > 0) / len(diffs)) if len(diffs) else 0.5
        fb = float(np.sum(diffs < 0) / len(diffs)) if len(diffs) else 0.5
        tend = 0.0
        if len(arr) >= 3:
            x = np.arange(len(arr), dtype=float)
            tend = float(np.polyfit(x, arr, 1)[0]) / (media + 1e-9)
        vol = desvio / (media + 1e-9)
        conf = min(1.0, len(arr) / 30.0)
        faixas = {_faixa_hora(hora, m) for m in g["minutos"]}
        for faixa in faixas:
            inserts.append((
                f"{tipo}:{local}:{dia}:{faixa}", tipo, local, dia, faixa,
                round(media,6), round(desvio,6), round(fa,4), round(fb,4),
                round(tend,6), round(vol,4), len(arr), round(conf,4),
            ))

    async with aiosqlite.connect(db.DB_PATH) as conn:
        await conn.execute("DELETE FROM features_agregadas")
        await conn.executemany("""
            INSERT INTO features_agregadas
            (grupo_key,tipo_evento,local,dia_semana,faixa_hora,
             media,desvio_padrao,freq_alta,freq_baixa,
             tendencia_media,volatilidade,total_amostras,confianca,
             atualizado_em)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))
        """, inserts)
        await conn.commit()

    logger.info(f"Features reconstruídas: {len(inserts):,} entradas.")
