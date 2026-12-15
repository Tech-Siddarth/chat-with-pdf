"""In-memory and disk-persisted NumPy cosine vector store for PDF chunks."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from src.pdf_processor import PageChunk


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows safely without producing NaNs on zero vectors."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms


class VectorStore:
    """Lightweight cosine-similarity vector store backed by NumPy."""

    def __init__(self) -> None:
        self._chunks: list[PageChunk] = []
        self._vectors: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[PageChunk]:
        return list(self._chunks)

    def add_chunks(
        self,
        chunks: list[PageChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Append chunks and their embeddings to the store."""
        if not chunks and not embeddings:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("Embeddings must be a 2D array of shape (n_chunks, dim).")

        normalized = _normalize_rows(matrix)

        if self._vectors is None:
            self._vectors = normalized
        else:
            if self._vectors.shape[1] != normalized.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._vectors.shape[1]}, got {normalized.shape[1]}."
                )
            self._vectors = np.vstack([self._vectors, normalized])

        self._chunks.extend(chunks)
        return len(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_filter: Iterable[str] | None = None,
    ) -> list[tuple[PageChunk, float]]:
        """Return up to top_k (PageChunk, cosine_similarity) results sorted descending."""
        if self._vectors is None or not self._chunks or top_k <= 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self._vectors.shape[1]:
            raise ValueError(
                f"Query dimension mismatch: expected {self._vectors.shape[1]}, got {query.shape[1]}."
            )
        query_norm = _normalize_rows(query)[0]

        scores = self._vectors @ query_norm

        allowed_sources = set(source_filter) if source_filter is not None else None
        if allowed_sources is not None:
            candidate_indices = [
                i for i, chunk in enumerate(self._chunks) if chunk.source in allowed_sources
            ]
        else:
            candidate_indices = list(range(len(self._chunks)))

        if not candidate_indices:
            return []

        candidate_scores = scores[candidate_indices]
        k = min(top_k, len(candidate_indices))
        top_local = np.argsort(candidate_scores)[::-1][:k]

        results: list[tuple[PageChunk, float]] = []
        for pos in top_local:
            idx = candidate_indices[int(pos)]
            results.append((self._chunks[idx], float(scores[idx])))
        return results

    def remove_source(self, source: str) -> int:
        """Remove all chunks belonging to a source filename. Returns count removed."""
        keep_indices = [i for i, c in enumerate(self._chunks) if c.source != source]
        removed = len(self._chunks) - len(keep_indices)
        if removed == 0:
            return 0

        if not keep_indices:
            self.clear()
            return removed

        self._chunks = [self._chunks[i] for i in keep_indices]
        assert self._vectors is not None
        self._vectors = self._vectors[keep_indices]
        return removed

    def clear(self) -> None:
        """Remove all chunks and vectors."""
        self._chunks = []
        self._vectors = None

    def get_source_summary(self) -> dict[str, dict[str, int]]:
        """Return per-source chunk count and distinct page count."""
        pages_by_source: dict[str, set[int]] = defaultdict(set)
        chunks_by_source: dict[str, int] = defaultdict(int)

        for chunk in self._chunks:
            pages_by_source[chunk.source].add(chunk.page)
            chunks_by_source[chunk.source] += 1

        return {
            source: {
                "chunks": chunks_by_source[source],
                "pages_indexed": len(pages_by_source[source]),
            }
            for source in sorted(chunks_by_source)
        }

    def save(self, directory: str | Path) -> None:
        """Persist vectors and chunk metadata to disk."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        metadata = [chunk.to_dict() for chunk in self._chunks]
        (target / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if self._vectors is not None:
            np.save(target / "vectors.npy", self._vectors)
        elif (target / "vectors.npy").exists():
            (target / "vectors.npy").unlink()

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        """Load a persisted VectorStore from disk, or return an empty one if absent."""
        target = Path(directory)
        meta_path = target / "metadata.json"
        vec_path = target / "vectors.npy"

        store = cls()
        if not meta_path.exists():
            return store

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [PageChunk.from_dict(item) for item in raw_meta]
        if not chunks or not vec_path.exists():
            return store

        vectors = np.load(vec_path).astype(np.float32)
        if len(chunks) != vectors.shape[0]:
            raise ValueError("Corrupted store: metadata count does not match vectors count.")

        store._chunks = chunks
        store._vectors = _normalize_rows(vectors)
        return store
