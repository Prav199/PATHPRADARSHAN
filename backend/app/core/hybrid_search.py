import re
import threading
import time
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import settings


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: int
    file_path: str
    symbol_name: str
    node_type: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    code: str
    rrf_score: float = Field(ge=0)
    dense_rank: int | None = Field(default=None, ge=1)
    sparse_rank: int | None = Field(default=None, ge=1)


class HybridSearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: str
    latency_ms: float = Field(ge=0)
    dense_latency_ms: float = Field(ge=0)
    sparse_latency_ms: float = Field(ge=0)
    total_indexed_chunks: int = Field(ge=0)
    results: list[SearchHit] = Field(default_factory=list)


class HybridSearchEngine:
    _REQUIRED_PAYLOAD_FIELDS = {
        "file_path",
        "symbol_name",
        "node_type",
        "start_line",
        "end_line",
        "code",
    }

    def __init__(self, collection_name: str = "code_chunks", rrf_k: int = 60):
        if rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer")

        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self.client = QdrantClient(path=settings.QDRANT_PATH)
        self.embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.vector_size = self.embedder.get_sentence_embedding_dimension()
        self._lock = threading.RLock()
        self._chunks_by_id: dict[int, dict[str, Any]] = {}
        self._ordered_ids: list[int] = []
        self._bm25: BM25Okapi | None = None

        self._ensure_collection()
        self._hydrate_bm25_from_qdrant()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    @staticmethod
    def tokenize_code(text: str) -> list[str]:
        identifiers = re.findall(r"[A-Za-z0-9_]+", text)
        tokens: list[str] = []
        for identifier in identifiers:
            tokens.append(identifier.lower())
            parts = re.sub(
                r"([A-Z]+)([A-Z][a-z])|([a-z0-9])([A-Z])",
                r"\1\3 \2\4",
                identifier,
            ).replace("_", " ").split()
            tokens.extend(part.lower() for part in parts if len(part) > 1)
        return tokens

    def _build_bm25_index(self, records: Iterable[tuple[int, dict[str, Any]]]) -> None:
        ordered_records = sorted(records, key=lambda record: record[0])
        self._chunks_by_id = {point_id: chunk for point_id, chunk in ordered_records}
        self._ordered_ids = list(self._chunks_by_id)
        tokenized_corpus = [
            self.tokenize_code(
                f"{chunk['symbol_name']} {chunk['file_path']} {chunk['code']}"
            )
            for chunk in self._chunks_by_id.values()
        ]
        self._bm25 = (
            BM25Okapi(tokenized_corpus)
            if tokenized_corpus and any(tokenized_corpus)
            else None
        )

    def _hydrate_bm25_from_qdrant(self) -> None:
        records: list[tuple[int, dict[str, Any]]] = []
        offset: int | str | None = None
        while True:
            page, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in page:
                if record.payload is None:
                    continue
                self._validate_payload(record.payload)
                records.append((int(record.id), record.payload))
            if next_offset is None:
                break
            offset = next_offset
        self._build_bm25_index(records)

    @classmethod
    def _validate_payload(cls, payload: dict[str, Any]) -> None:
        missing_fields = cls._REQUIRED_PAYLOAD_FIELDS.difference(payload)
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"Qdrant payload is missing required fields: {missing}")
        if not isinstance(payload["code"], str):
            raise ValueError("Qdrant payload field 'code' must be a string")
        for field in ("file_path", "symbol_name", "node_type"):
            if not isinstance(payload[field], str):
                raise ValueError(f"Qdrant payload field {field!r} must be a string")
        for field in ("start_line", "end_line"):
            if not isinstance(payload[field], int) or payload[field] < 1:
                raise ValueError(f"Qdrant payload field {field!r} must be a positive integer")

    def index_chunks(
        self, chunks: list[dict[str, Any]], recreate: bool = True
    ) -> dict[str, Any]:
        start_time = time.perf_counter()
        with self._lock:
            if not chunks:
                if recreate and self.client.collection_exists(self.collection_name):
                    self.client.delete_collection(self.collection_name)
                    self._ensure_collection()
                self._hydrate_bm25_from_qdrant()
                elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
                return {"indexed_count": 0, "indexing_latency_ms": elapsed_ms}

            for chunk in chunks:
                self._validate_payload(chunk)

            texts_to_embed = [
                f"File: {chunk['file_path']} | Symbol: {chunk['symbol_name']}\n{chunk['code']}"
                for chunk in chunks
            ]
            vectors = self.embedder.encode(
                texts_to_embed,
                show_progress_bar=False,
            ).tolist()
            if len(vectors) != len(chunks):
                raise RuntimeError("Embedding model returned an unexpected vector count")

            if recreate:
                if self.client.collection_exists(self.collection_name):
                    self.client.delete_collection(self.collection_name)
                self._ensure_collection()
                first_id = 0
            else:
                all_existing: list[int] = []
                offset: int | str | None = None
                while True:
                    page, next_offset = self.client.scroll(
                        collection_name=self.collection_name,
                        limit=1000,
                        offset=offset,
                        with_payload=False,
                        with_vectors=False,
                    )
                    all_existing.extend(int(point.id) for point in page)
                    if next_offset is None:
                        break
                    offset = next_offset
                first_id = max(all_existing, default=-1) + 1

            points = [
                models.PointStruct(
                    id=first_id + index,
                    vector=vector,
                    payload=chunk,
                )
                for index, (vector, chunk) in enumerate(zip(vectors, chunks))
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            self._hydrate_bm25_from_qdrant()

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {"indexed_count": len(chunks), "indexing_latency_ms": elapsed_ms}

    def search(self, query: str, top_k: int = 5) -> HybridSearchResponse:
        if top_k < 1:
            raise ValueError("top_k must be a positive integer")

        total_start = time.perf_counter()
        with self._lock:
            if not self._chunks_by_id:
                total_ms = round((time.perf_counter() - total_start) * 1000, 2)
                return HybridSearchResponse(
                    query=query,
                    latency_ms=total_ms,
                    dense_latency_ms=0.0,
                    sparse_latency_ms=0.0,
                    total_indexed_chunks=0,
                    results=[],
                )

            candidate_limit = min(max(top_k * 3, 15), len(self._chunks_by_id))

            dense_start = time.perf_counter()
            query_vector = self.embedder.encode(
                query, show_progress_bar=False
            ).tolist()
            dense_response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=candidate_limit,
                with_payload=False,
            )
            dense_ranks = {
                int(point.id): rank
                for rank, point in enumerate(dense_response.points, start=1)
            }
            unknown_ids = dense_ranks.keys() - self._chunks_by_id.keys()
            if unknown_ids:
                raise RuntimeError(
                    "Qdrant returned points missing from the hydrated payload index"
                )
            dense_ms = round((time.perf_counter() - dense_start) * 1000, 2)

            sparse_start = time.perf_counter()
            sparse_ranks: dict[int, int] = {}
            if self._bm25 is not None:
                query_tokens = self.tokenize_code(query)
                scores = self._bm25.get_scores(query_tokens)
                scored = [
                    (self._ordered_ids[index], float(score))
                    for index, score in enumerate(scores)
                    if score > 0
                ]
                scored.sort(key=lambda result: (-result[1], result[0]))
                sparse_ranks = {
                    point_id: rank
                    for rank, (point_id, _) in enumerate(
                        scored[:candidate_limit], start=1
                    )
                }
            sparse_ms = round((time.perf_counter() - sparse_start) * 1000, 2)

            scores: dict[int, float] = {}
            candidate_ids = set(dense_ranks) | set(sparse_ranks)
            for point_id in candidate_ids:
                score = 0.0
                if point_id in dense_ranks:
                    score += 1.0 / (self.rrf_k + dense_ranks[point_id])
                if point_id in sparse_ranks:
                    score += 1.0 / (self.rrf_k + sparse_ranks[point_id])
                scores[point_id] = score

            ranked_ids = sorted(
                scores,
                key=lambda point_id: (-scores[point_id], point_id),
            )[:top_k]
            hits = [
                SearchHit(
                    chunk_id=point_id,
                    file_path=self._chunks_by_id[point_id]["file_path"],
                    symbol_name=self._chunks_by_id[point_id]["symbol_name"],
                    node_type=self._chunks_by_id[point_id]["node_type"],
                    start_line=self._chunks_by_id[point_id]["start_line"],
                    end_line=self._chunks_by_id[point_id]["end_line"],
                    code=self._chunks_by_id[point_id]["code"],
                    rrf_score=round(scores[point_id], 6),
                    dense_rank=dense_ranks.get(point_id),
                    sparse_rank=sparse_ranks.get(point_id),
                )
                for point_id in ranked_ids
            ]
            total_indexed_chunks = len(self._chunks_by_id)
            total_ms = round((time.perf_counter() - total_start) * 1000, 2)

        return HybridSearchResponse(
            query=query,
            latency_ms=total_ms,
            dense_latency_ms=dense_ms,
            sparse_latency_ms=sparse_ms,
            total_indexed_chunks=total_indexed_chunks,
            results=hits,
        )
