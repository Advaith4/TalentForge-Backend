import json
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import chromadb
from sqlalchemy import Connection, text

from src.config import settings
from src.database.connection import engine, tenant_vector_connection

logger = logging.getLogger(__name__)

DEFAULT_COLLECTIONS = (
    "company_policies",
    "job_descriptions",
    "candidate_profiles",
    "interview_reports",
    "employee_knowledge",
)


def _format_vector(embedding: list[float]) -> str:
    """Format a float list as a pgvector literal string."""
    return "[" + ",".join(f"{float(v):.8f}" for v in embedding) + "]"


def _build_pg_where(where: dict[str, Any] | None, params: dict[str, Any], prefix: str = "w") -> str:
    """Translate Chroma-style metadata filter dicts into PostgreSQL JSONB SQL predicates."""
    if not where:
        return ""

    clauses: list[str] = []
    if "$and" in where and isinstance(where["$and"], list):
        for idx, sub in enumerate(where["$and"]):
            sub_sql = _build_pg_where(sub, params, prefix=f"{prefix}_and_{idx}")
            if sub_sql:
                clauses.append(sub_sql)
        return " AND ".join(clauses)

    for idx, (key, value) in enumerate(where.items()):
        if key.startswith("$"):
            continue
        if isinstance(value, dict) and "$in" in value and isinstance(value["$in"], list):
            in_vals = [str(v) for v in value["$in"]]
            if not in_vals:
                clauses.append("FALSE")
                continue
            param_name = f"{prefix}_in_{idx}"
            key_name = f"{prefix}_key_{idx}"
            params[param_name] = in_vals
            params[key_name] = key
            clauses.append(f"(metadata ->> CAST(:{key_name} AS text)) = ANY(:{param_name})")
        else:
            param_name = f"{prefix}_eq_{idx}"
            params[param_name] = json.dumps({key: value})
            clauses.append(f"metadata @> CAST(:{param_name} AS jsonb)")

    return " AND ".join(clauses)


class _PgVectorCollectionProxy:
    """Minimal collection proxy for compatibility with callers inspecting .get()."""

    def __init__(self, service: "ChromaService", collection_name: str):
        self.service = service
        self.name = collection_name

    def get(self, ids: list[str] | None = None, where: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"collection": self.name}
        sql = "SELECT id, content, metadata FROM rag_chunks WHERE tenant_id = :tenant_id AND collection_name = :collection"
        if ids:
            params["ids"] = [str(i) for i in ids]
            sql += " AND id = ANY(:ids)"
        where_sql = _build_pg_where(where, params)
        if where_sql:
            sql += f" AND {where_sql}"

        with tenant_vector_connection() as (conn, tenant_id):
            rows = conn.execute(text(sql), {**params, "tenant_id": tenant_id}).fetchall()
        return {
            "ids": [r[0] for r in rows],
            "documents": [r[1] for r in rows],
            "metadatas": [r[2] if isinstance(r[2], dict) else json.loads(r[2] or "{}") for r in rows],
        }


class ChromaService:
    """Vector store service backed by pgvector on PostgreSQL or local ChromaDB when a storage path is given."""

    def __init__(self, storage_path: str | Path | None = None):
        env_path = os.getenv("RAG_CHROMA_PATH")
        use_pgvector = (
            storage_path is None
            and not env_path
            and engine.dialect.name == "postgresql"
        )
        self.backend = "pgvector" if use_pgvector else "chromadb"
        if self.backend == "chromadb" and settings.TENANT_ISOLATION_MODE == "enforced":
            raise RuntimeError("Enforced tenant isolation requires the PostgreSQL vector store")
        self.storage_path: Path | None = None
        self.client = None
        self._collections: dict[str, Any] = {}

        if self.backend == "pgvector":
            logger.info("Initialized RAG vector store using Supabase pgvector (rag_chunks)")
        else:
            self.storage_path = Path(storage_path or env_path or "data/chroma")
            self.storage_path.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.storage_path))
            self._collections = {
                name: self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
                for name in DEFAULT_COLLECTIONS
            }
            logger.info("Initialized ChromaDB at %s", self.storage_path)

    def heartbeat(self) -> int:
        if self.backend == "pgvector":
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return 1
        return self.client.heartbeat()

    def get_collection(self, name: str):
        if name not in DEFAULT_COLLECTIONS:
            raise ValueError(f"Unsupported RAG collection: {name}")
        if self.backend == "pgvector":
            return _PgVectorCollectionProxy(self, name)
        if name not in self._collections:
            self._collections[name] = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    def add_chunks(
        self,
        collection_name: str,
        ids: list[str],
        chunks: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not chunks:
            return
        if self.backend == "pgvector":
            self.upsert_documents(collection_name, ids, chunks, embeddings, metadatas)
            return
        logger.info("Storing %s chunk(s) in RAG collection %s", len(chunks), collection_name)
        self.get_collection(collection_name).add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def upsert_documents(
        self,
        collection_name: str,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        *,
        transaction: tuple[Connection, int] | None = None,
    ) -> None:
        if not documents:
            return
        if collection_name not in DEFAULT_COLLECTIONS:
            raise ValueError(f"Unsupported RAG collection: {collection_name}")

        if self.backend == "pgvector":
            logger.info("Upserting %s RAG document(s) in pgvector %s", len(documents), collection_name)
            stmt = text(
                """
                INSERT INTO rag_chunks (tenant_id, id, collection_name, content, embedding, metadata)
                VALUES (:tenant_id, :id, :collection_name, :content, CAST(:embedding AS vector), CAST(:metadata AS jsonb))
                ON CONFLICT (tenant_id, collection_name, id) DO UPDATE SET
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata
                """
            )
            connection = nullcontext(transaction) if transaction is not None else tenant_vector_connection()
            with connection as (conn, tenant_id):
                for idx, doc_id in enumerate(ids):
                    conn.execute(
                        stmt,
                        {
                            "tenant_id": tenant_id,
                            "id": str(doc_id),
                            "collection_name": collection_name,
                            "content": documents[idx],
                            "embedding": _format_vector(embeddings[idx]),
                            "metadata": json.dumps(metadatas[idx] if idx < len(metadatas) else {}),
                        },
                    )
            return

        if transaction is not None:
            raise ValueError("Transactional RAG writes require pgvector")
        logger.info("Upserting %s RAG document(s) in %s", len(documents), collection_name)
        self.get_collection(collection_name).upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def delete_ids(self, collection_name: str, ids: list[str]) -> None:
        if not ids:
            return
        if self.backend == "pgvector":
            logger.info("Deleting %s RAG document(s) from pgvector %s", len(ids), collection_name)
            with tenant_vector_connection() as (conn, tenant_id):
                conn.execute(
                    text("DELETE FROM rag_chunks WHERE tenant_id = :tenant_id AND collection_name = :collection AND id = ANY(:ids)"),
                    {"tenant_id": tenant_id, "collection": collection_name, "ids": [str(i) for i in ids]},
                )
            return
        logger.info("Deleting %s RAG document(s) from %s", len(ids), collection_name)
        self.get_collection(collection_name).delete(ids=ids)

    def delete_where(self, collection_name: str, where: dict[str, Any]) -> None:
        if self.backend == "pgvector":
            logger.info("Deleting RAG documents from pgvector %s where=%s", collection_name, where)
            params: dict[str, Any] = {"collection": collection_name}
            sql = "DELETE FROM rag_chunks WHERE tenant_id = :tenant_id AND collection_name = :collection"
            where_sql = _build_pg_where(where, params)
            if where_sql:
                sql += f" AND {where_sql}"
            with tenant_vector_connection() as (conn, tenant_id):
                conn.execute(text(sql), {**params, "tenant_id": tenant_id})
            return
        logger.info("Deleting RAG documents from %s where=%s", collection_name, where)
        self.get_collection(collection_name).delete(where=where)

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if collection_name not in DEFAULT_COLLECTIONS:
            raise ValueError(f"Unsupported RAG collection: {collection_name}")

        if self.backend == "pgvector":
            params: dict[str, Any] = {
                "collection": collection_name,
                "qvec": _format_vector(query_embedding),
                "top_k": int(top_k),
            }
            sql = (
                "SELECT id, content, metadata, (embedding <=> CAST(:qvec AS vector)) AS distance "
                "FROM rag_chunks WHERE tenant_id = :tenant_id AND collection_name = :collection"
            )
            where_sql = _build_pg_where(where, params)
            if where_sql:
                sql += f" AND {where_sql}"
            sql += " ORDER BY embedding <=> CAST(:qvec AS vector) ASC LIMIT :top_k"

            with tenant_vector_connection() as (conn, tenant_id):
                rows = conn.execute(text(sql), {**params, "tenant_id": tenant_id}).fetchall()

            return [
                {
                    "id": row[0],
                    "content": row[1],
                    "metadata": row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}"),
                    "distance": float(row[3]) if row[3] is not None else None,
                    "collection": collection_name,
                }
                for row in rows
            ]

        collection = self.get_collection(collection_name)
        result = collection.query(query_embeddings=[query_embedding], n_results=top_k, where=where)
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        ids = result.get("ids", [[]])[0]
        matches = []
        for index, document in enumerate(documents):
            matches.append(
                {
                    "id": ids[index] if index < len(ids) else "",
                    "content": document,
                    "metadata": metadatas[index] if index < len(metadatas) else {},
                    "distance": distances[index] if index < len(distances) else None,
                    "collection": collection_name,
                }
            )
        return matches
