"""
vector_store.py — Banco vetorial local (ChromaDB persistente).
Guarda texto + metadados dos três eventos (Rua, Bitcoin, Rodovia) para busca semântica.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from typing import Any, Optional

logger = logging.getLogger(__name__)

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "chroma_db")
COLLECTION_NAME = "eventos_previsao"

_client = None
_collection = None
_chroma_failed = False
_collection_lock = threading.Lock()


class ChromaUnavailableError(RuntimeError):
    """Pacote instalado mas o cliente persistente não pôde ser iniciado (disco, versão, DB corrompido)."""


try:
    import chromadb

    _CHROMA_AVAILABLE = True
except ImportError:
    chromadb = None  # type: ignore
    _CHROMA_AVAILABLE = False


def chroma_disponivel() -> bool:
    return _CHROMA_AVAILABLE


def chroma_cliente_indisponivel() -> bool:
    """True após falha ao criar PersistentClient (evita 500 repetidos no hub)."""
    return _chroma_failed


def get_collection():
    """Coleção única com filtro por metadata `tipo`."""
    global _client, _collection, _chroma_failed
    if not _CHROMA_AVAILABLE:
        raise RuntimeError("chromadb não instalado. Execute: pip install chromadb")
    if _chroma_failed:
        raise ChromaUnavailableError(
            "ChromaDB indisponível após falha anterior ao iniciar o cliente."
        )
    if _collection is not None:
        return _collection
    with _collection_lock:
        if _chroma_failed:
            raise ChromaUnavailableError(
                "ChromaDB indisponível após falha anterior ao iniciar o cliente."
            )
        if _collection is not None:
            return _collection
        os.makedirs(CHROMA_DIR, exist_ok=True)
        last_err: Optional[BaseException] = None
        for attempt in range(2):
            try:
                # Chroma 1.x: estado global por path; falhas intermitentes ou corrida
                # deixam RustBindingsAPI inconsistente — limpar cache e repetir uma vez.
                _client = chromadb.PersistentClient(path=CHROMA_DIR)
                _collection = _client.get_or_create_collection(
                    name=COLLECTION_NAME,
                    metadata={"descricao": "Previsao.io — Rua, Bitcoin, Rodovia"},
                )
                logger.info("ChromaDB: coleção %r em %s", COLLECTION_NAME, CHROMA_DIR)
                return _collection
            except Exception as e:
                last_err = e
                _client = None
                _collection = None
                if attempt == 0:
                    try:
                        from chromadb.api.shared_system_client import SharedSystemClient

                        SharedSystemClient.clear_system_cache()
                    except Exception:
                        pass
                    time.sleep(0.25)
                    continue
                break
        _chroma_failed = True
        logger.warning(
            "ChromaDB: falha ao iniciar PersistentClient em %s: %s",
            CHROMA_DIR,
            last_err,
            exc_info=True,
        )
        raise ChromaUnavailableError(
            "Não foi possível iniciar o ChromaDB local. Verifique a pasta data/chroma_db e a versão do pacote chromadb."
        ) from last_err


def add_registro(
    tipo: str,
    texto_livre: str,
    *,
    resposta_curta: Optional[str] = None,
    extra_meta: Optional[dict[str, Any]] = None,
) -> str:
    """
    Insere registro: o texto completo é embedado; metadados ficam filtráveis.
    """
    coll = get_collection()  # pode levantar ChromaUnavailableError
    rid = str(uuid.uuid4())
    ts = time.time()
    doc_parts = [f"[{tipo}]", texto_livre.strip()]
    if resposta_curta:
        doc_parts.append(f"Resposta registrada: {resposta_curta.strip()}")
    documento = "\n".join(doc_parts)

    meta: dict[str, Any] = {
        "tipo": tipo,
        "ts": ts,
        "resposta_curta": (resposta_curta or "")[:500],
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if k in ("tipo", "ts"):
                continue
            s = str(v)
            meta[str(k)[:60]] = s[:500]

    coll.add(ids=[rid], documents=[documento], metadatas=[meta])
    return rid


def listar_recentes(tipo: str, limit: int = 30) -> list[dict[str, Any]]:
    """Lista últimos registros de um tipo (ordenados por ts)."""
    try:
        coll = get_collection()
    except ChromaUnavailableError:
        return []
    res = coll.get(where={"tipo": tipo}, limit=max(limit * 3, 50), include=["metadatas", "documents"])
    ids = res.get("ids") or []
    metas = res.get("metadatas") or []
    docs = res.get("documents") or []
    rows = []
    for i, rid in enumerate(ids):
        m = dict(metas[i]) if i < len(metas) else {}
        d = docs[i] if i < len(docs) else ""
        rows.append({"id": rid, "metadata": m, "documento": d[:2000]})
    rows.sort(key=lambda r: float(r["metadata"].get("ts") or 0), reverse=True)
    return rows[:limit]


def apagar_registro(registro_id: str, tipo: str) -> bool:
    """Remove um documento se existir e o metadata `tipo` coincidir (normalizado)."""
    rid = (registro_id or "").strip()
    if not rid:
        return False
    tipo_n = str(tipo or "").strip().lower()
    try:
        coll = get_collection()
    except ChromaUnavailableError:
        return False
    res = coll.get(ids=[rid], include=["metadatas"])
    ids = res.get("ids") or []
    if not ids:
        return False
    metas = res.get("metadatas") or []
    m = dict(metas[0]) if metas else {}
    meta_tipo = str(m.get("tipo", "")).strip().lower()
    # Só bloqueia se houver tipo nos metadados e for diferente (Chroma 1.x pode devolver str)
    if meta_tipo and tipo_n and meta_tipo != tipo_n:
        return False
    coll.delete(ids=[rid])
    return True


def apagar_registros_por_tipo(tipo: str) -> int:
    """Remove todos os documentos com metadata tipo (em lotes)."""
    try:
        coll = get_collection()
    except ChromaUnavailableError:
        return 0
    total = 0
    while True:
        res = coll.get(where={"tipo": tipo}, limit=500, include=[])
        ids = res.get("ids") or []
        if not ids:
            break
        coll.delete(ids=ids)
        total += len(ids)
    return total


def _listar_ids_ts_por_tipo(coll: Any, tipo_n: str) -> list[tuple[str, float]]:
    """Lista (id, ts) de todos os documentos do tipo (paginação se suportada)."""
    out: list[tuple[str, float]] = []
    page = 500
    offset = 0
    while True:
        try:
            res = coll.get(
                where={"tipo": tipo_n},
                limit=page,
                offset=offset,
                include=["metadatas"],
            )
        except TypeError:
            res = coll.get(
                where={"tipo": tipo_n},
                limit=50_000,
                include=["metadatas"],
            )
            offset = -1
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        for i, rid in enumerate(ids):
            m = dict(metas[i]) if i < len(metas) else {}
            out.append((rid, float(m.get("ts") or 0.0)))
        if offset < 0:
            break
        if len(ids) < page:
            break
        offset += len(ids)
    return out


def apagar_registros_por_tipo_exceto_mais_recente(tipo: str) -> tuple[int, Optional[str]]:
    """
    Remove notas Chroma do tipo, exceto a de metadata `ts` mais recente
    (empate: mantém o id lexicograficamente menor).
    Devolve (quantidade_apagada, id_mantido ou None se não havia registos).
    """
    tipo_n = str(tipo or "").strip().lower()
    try:
        coll = get_collection()
    except ChromaUnavailableError:
        return 0, None
    rows = _listar_ids_ts_por_tipo(coll, tipo_n)
    if not rows:
        return 0, None
    max_ts = max(ts for _, ts in rows)
    candidatos = [rid for rid, ts in rows if ts == max_ts]
    keep_id = min(candidatos)
    to_del = [rid for rid, _ in rows if rid != keep_id]
    if not to_del:
        return 0, keep_id
    for i in range(0, len(to_del), 200):
        coll.delete(ids=to_del[i : i + 200])
    return len(to_del), keep_id


def buscar_semantica(tipo: str, consulta: str, k: int = 8) -> list[dict[str, Any]]:
    """Busca por similaridade dentro do mesmo tipo."""
    try:
        coll = get_collection()
    except ChromaUnavailableError:
        return []
    q = coll.query(
        query_texts=[consulta],
        n_results=k,
        where={"tipo": tipo},
        include=["metadatas", "documents", "distances"],
    )
    ids = (q.get("ids") or [[]])[0]
    metas = (q.get("metadatas") or [[]])[0]
    docs = (q.get("documents") or [[]])[0]
    dists = (q.get("distances") or [[]])[0]
    out = []
    for i, rid in enumerate(ids):
        out.append(
            {
                "id": rid,
                "metadata": dict(metas[i]) if i < len(metas) else {},
                "trecho": (docs[i] if i < len(docs) else "")[:1500],
                "distancia": float(dists[i]) if i < len(dists) else None,
            }
        )
    return out
