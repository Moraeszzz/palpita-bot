"""
rebuild_features.py — Reconstrói as features_agregadas a partir dos dados históricos.
Uso: python rebuild_features.py [--dias 30]

Carrega todos os dados em memória (única query), agrupa por (tipo,local,dia,hora),
calcula features via numpy e salva em batch no banco.
Muito mais rápido que processar grupo a grupo com I/O.
"""

import asyncio
import os
import sys
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.environ.setdefault("BOT_TOKEN", "rebuild_script")

import aiosqlite
import numpy as np
import database as db
import learning_engine as le

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def rebuild_features(dias: int = 30, verbose: bool = True) -> dict:
    """
    Reconstrói todas as features_agregadas.

    Estratégia:
    - Uma única query traz todos os eventos do período
    - Agrupamento em memória por (tipo, local, dia_semana, hora)
    - Cálculo de features com numpy
    - Para cada grupo, uma entrada por faixa de 10min distinta (cobertura total)
    - Upsert em batch com executemany

    Returns:
        dict com estatísticas do rebuild
    """
    await db.init_db()

    # 1. Carrega todos os eventos do período em memória
    async with aiosqlite.connect(db.DB_PATH) as conn:
        cur = await conn.execute(f"""
            SELECT tipo_evento, local, dia_semana, hora, minuto, valor
            FROM historico_eventos
            WHERE timestamp >= datetime('now', '-{dias} days')
              AND valor IS NOT NULL
            ORDER BY tipo_evento, local, dia_semana, hora, timestamp
        """)
        all_rows = await cur.fetchall()

    if verbose:
        logger.info(f"Eventos carregados: {len(all_rows):,}")

    if not all_rows:
        return {"erro": "Nenhum evento no banco. Execute o simulador ou ligue o bot primeiro."}

    # 2. Agrupa em memória
    grupos: dict[tuple, dict] = {}
    for tipo, local, dia, hora, minuto, val in all_rows:
        k = (tipo, local, int(dia), int(hora))
        if k not in grupos:
            grupos[k] = {"vals": [], "minutos": set()}
        grupos[k]["vals"].append(float(val))
        grupos[k]["minutos"].add(int(minuto))

    if verbose:
        logger.info(f"Grupos distintos (tipo/local/dia/hora): {len(grupos):,}")

    # 3. Calcula features e prepara batch de upserts
    inserts = []
    grupos_com_dados = 0

    for (tipo, local, dia, hora), g in grupos.items():
        vals = g["vals"]
        if len(vals) < 3:
            continue

        arr = np.array(vals, dtype=float)
        media = float(np.mean(arr))
        desvio = float(np.std(arr))

        diffs = np.diff(arr)
        freq_alta  = float(np.sum(diffs > 0) / len(diffs)) if len(diffs) > 0 else 0.5
        freq_baixa = float(np.sum(diffs < 0) / len(diffs)) if len(diffs) > 0 else 0.5

        if len(arr) >= 3:
            x = np.arange(len(arr), dtype=float)
            slope = float(np.polyfit(x, arr, 1)[0])
            tend = slope / (media + 1e-9)
        else:
            tend = 0.0

        vol  = desvio / (media + 1e-9)
        conf = min(1.0, len(arr) / 100.0)

        # Cria entrada para cada faixa de 10min observada no grupo
        faixas = {le._faixa_hora(hora, m) for m in g["minutos"]}

        for faixa in faixas:
            grupo_key = f"{tipo}:{local}:{dia}:{faixa}"
            inserts.append((
                grupo_key, tipo, local, dia, faixa,
                round(media, 6), round(desvio, 6),
                round(freq_alta, 4), round(freq_baixa, 4),
                round(tend, 6), round(vol, 4),
                len(arr), round(conf, 4),
            ))

        grupos_com_dados += 1

    if verbose:
        logger.info(f"Upserts preparados: {len(inserts):,}")

    # 4. Limpa e reinsere em batch
    async with aiosqlite.connect(db.DB_PATH) as conn:
        await conn.execute("DELETE FROM features_agregadas")
        await conn.executemany("""
            INSERT INTO features_agregadas
              (grupo_key, tipo_evento, local, dia_semana, faixa_hora,
               media, desvio_padrao, freq_alta, freq_baixa,
               tendencia_media, volatilidade, total_amostras, confianca,
               atualizado_em)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))
        """, inserts)
        await conn.commit()

        cur = await conn.execute(
            "SELECT COUNT(*) FROM features_agregadas WHERE total_amostras > 0"
        )
        (total_features,) = await cur.fetchone()

    resultado = {
        "eventos_processados": len(all_rows),
        "grupos_com_dados": grupos_com_dados,
        "features_salvas": len(inserts),
        "features_com_amostras": total_features,
    }

    if verbose:
        logger.info(
            f"Rebuild concluído ✅ | "
            f"{grupos_com_dados} grupos | "
            f"{total_features:,} features com amostras"
        )

    return resultado


async def main():
    parser = argparse.ArgumentParser(description="Rebuild features do histórico de 30 dias")
    parser.add_argument("--dias", type=int, default=30, help="Janela em dias (default: 30)")
    args = parser.parse_args()
    result = await rebuild_features(dias=args.dias)
    if "erro" in result:
        print(f"ERRO: {result['erro']}")
    else:
        print(f"\n✅ Rebuild finalizado:")
        for k, v in result.items():
            print(f"   {k}: {v:,}" if isinstance(v, int) else f"   {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
