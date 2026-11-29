"""FAISS-backed local vector store using IndexIDMap2 and IndexFlatIP for cosine similarity."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.vectorstore.vector_config import (
    IndexMetadata,
    VectorIndexConfig,
)
from app.vectorstore.vector_errors import (
    CorruptedIndexError,
    IndexNotFoundError,
    InvalidVectorDataError,
    VectorDimensionMismatchError,
)


def _now_utc_str() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class FaissVectorStore:
    """Manages an in-memory and on-disk FAISS vector index with explicit chunk ID mapping."""

    def __init__(
        self,
        base_dir: Path,
        config: VectorIndexConfig | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._config = config or VectorIndexConfig()
        self._index: faiss.IndexIDMap2 | None = None
        self._metadata: IndexMetadata | None = None
        self._id_set: set[int] = set()

        # Isolate index storage by model name to prevent mixing incompatible dimensions
        sanitized_name = self._config.model_name.replace("/", "__")
        self._index_dir = self._base_dir / sanitized_name
        self._index_file = self._index_dir / "index.faiss"
        self._metadata_file = self._index_dir / "index_metadata.json"

    @property
    def config(self) -> VectorIndexConfig:
        return self._config

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    @property
    def total_vectors(self) -> int:
        if self._index is None:
            return 0
        return self._index.ntotal

    @property
    def indexed_chunk_ids(self) -> set[int]:
        return set(self._id_set)

    def initialize_new_index(self) -> None:
        """Create a fresh, empty IndexIDMap2(IndexFlatIP) matching the configured dimensions."""
        flat_index = faiss.IndexFlatIP(self._config.dimensions)
        self._index = faiss.IndexIDMap2(flat_index)
        self._id_set.clear()
        self._metadata = IndexMetadata(
            model_name=self._config.model_name,
            dimensions=self._config.dimensions,
            vector_count=0,
            index_type=self._config.index_type,
            metric=self._config.metric,
            model_version=self._config.model_version,
        )

    def is_index_persisted(self) -> bool:
        """Check if both the index and metadata files exist on disk."""
        return self._index_file.exists() and self._metadata_file.exists()

    def load_index(self) -> None:
        """Load an existing FAISS index and its metadata from disk."""
        if not self.is_index_persisted():
            raise IndexNotFoundError(
                f"No persistent index found at '{self._index_dir}'."
            )

        try:
            # 1. Read metadata
            with self._metadata_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            meta = IndexMetadata.from_dict(data)

            # Validate dimensions and model compatibility
            if meta.dimensions != self._config.dimensions:
                raise VectorDimensionMismatchError(
                    f"Index dimensions ({meta.dimensions}) do not match configured dimensions ({self._config.dimensions})."
                )
            if meta.model_name != self._config.model_name:
                raise CorruptedIndexError(
                    f"Index model '{meta.model_name}' does not match configured model '{self._config.model_name}'."
                )

            # 2. Read FAISS index
            index = faiss.read_index(str(self._index_file))
            if not isinstance(index, faiss.IndexIDMap2):
                # Wrap if needed
                index = faiss.IndexIDMap2(index)

            self._index = index
            self._metadata = meta

            # Reconstruct active ID set from IDMap2
            id_list = faiss.vector_to_array(self._index.id_map)
            self._id_set = set(id_list.tolist())

        except (VectorDimensionMismatchError, CorruptedIndexError):
            raise
        except Exception as exc:
            raise CorruptedIndexError(
                f"Failed to read index file '{self._index_file}': {exc}"
            ) from exc

    def save_index(self) -> None:
        """Persist the current in-memory FAISS index and metadata atomically to disk."""
        if self._index is None:
            raise IndexNotFoundError("Cannot save uninitialized index.")

        self._index_dir.mkdir(parents=True, exist_ok=True)
        tmp_index_file = self._index_file.with_suffix(".tmp")
        tmp_meta_file = self._metadata_file.with_suffix(".tmp")

        try:
            # Write FAISS index to temp file
            faiss.write_index(self._index, str(tmp_index_file))

            # Update and write metadata
            if self._metadata is None:
                self._metadata = IndexMetadata(
                    model_name=self._config.model_name,
                    dimensions=self._config.dimensions,
                    vector_count=self._index.ntotal,
                    index_type=self._config.index_type,
                    metric=self._config.metric,
                    model_version=self._config.model_version,
                )
            else:
                self._metadata.vector_count = self._index.ntotal
                self._metadata.last_updated = _now_utc_str()

            with tmp_meta_file.open("w", encoding="utf-8") as f:
                json.dump(self._metadata.to_dict(), f, indent=2)

            # Atomic replace
            tmp_index_file.replace(self._index_file)
            tmp_meta_file.replace(self._metadata_file)
        finally:
            if tmp_index_file.exists():
                tmp_index_file.unlink()
            if tmp_meta_file.exists():
                tmp_meta_file.unlink()

    def add_vectors(
        self,
        vectors: Sequence[Sequence[float]] | np.ndarray,
        ids: Sequence[int] | np.ndarray,
    ) -> int:
        """Add vectors with unique chunk IDs to the FAISS index."""
        if len(vectors) == 0:
            return 0
        if len(vectors) != len(ids):
            raise InvalidVectorDataError(
                f"Vector count ({len(vectors)}) does not match ID count ({len(ids)})."
            )

        if self._index is None:
            self.initialize_new_index()
            assert self._index is not None

        # Convert and validate numpy arrays
        v_arr = np.asarray(vectors, dtype=np.float32)
        id_arr = np.asarray(ids, dtype=np.int64)

        if v_arr.ndim != 2:
            raise InvalidVectorDataError(
                f"Expected 2D vector array (N, D), got shape {v_arr.shape}."
            )
        if v_arr.shape[1] != self._config.dimensions:
            raise VectorDimensionMismatchError(
                f"Vector dimension {v_arr.shape[1]} does not match index dimension {self._config.dimensions}."
            )
        if np.isnan(v_arr).any() or np.isinf(v_arr).any():
            raise InvalidVectorDataError("Vectors contain NaN or infinity.")

        # Filter out IDs that already exist in the index (deduplication)
        new_indices: list[int] = []
        for i, chunk_id in enumerate(id_arr):
            cid = int(chunk_id)
            if cid not in self._id_set:
                new_indices.append(i)
                self._id_set.add(cid)

        if not new_indices:
            return 0

        sub_vectors = v_arr[new_indices]
        sub_ids = id_arr[new_indices]

        # Ensure L2 normalization for accurate inner product cosine similarity
        faiss.normalize_L2(sub_vectors)

        self._index.add_with_ids(sub_vectors, sub_ids)
        return len(sub_ids)

    def remove_vectors(self, ids: Sequence[int]) -> int:
        """Remove specific chunk IDs from the FAISS index."""
        if self._index is None or not ids:
            return 0

        target_ids = [int(i) for i in ids if int(i) in self._id_set]
        if not target_ids:
            return 0

        selector = faiss.IDSelectorBatch(
            np.asarray(target_ids, dtype=np.int64),
        )
        removed = self._index.remove_ids(selector)
        for tid in target_ids:
            self._id_set.discard(tid)

        return removed

    def search_vectors(
        self,
        query_vector: Sequence[float] | np.ndarray,
        top_k: int = 5,
        min_similarity: float = -1.0,
    ) -> list[tuple[int, float]]:
        """Search the index for the top_k most similar vectors.

        Returns a list of `(chunk_id, similarity_score)` tuples sorted descending by score.
        """
        if self._index is None or self._index.ntotal == 0 or top_k <= 0:
            return []

        q_arr = np.asarray(query_vector, dtype=np.float32)
        if q_arr.ndim == 1:
            q_arr = q_arr.reshape(1, -1)
        elif q_arr.ndim != 2:
            raise InvalidVectorDataError(
                f"Query vector must be 1D or 2D, got shape {q_arr.shape}."
            )

        if q_arr.shape[1] != self._config.dimensions:
            raise VectorDimensionMismatchError(
                f"Query dimension {q_arr.shape[1]} does not match index dimension {self._config.dimensions}."
            )
        if np.isnan(q_arr).any() or np.isinf(q_arr).any():
            raise InvalidVectorDataError("Query vector contains NaN or infinity.")

        # Normalize query vector for cosine similarity
        faiss.normalize_L2(q_arr)

        k = min(top_k, self._index.ntotal)
        scores, ids = self._index.search(q_arr, k)

        results: list[tuple[int, float]] = []
        for score, chunk_id in zip(scores[0], ids[0]):
            cid = int(chunk_id)
            if cid != -1 and float(score) >= min_similarity:
                results.append((cid, float(score)))

        return results

    def clear(self) -> None:
        """Reset the in-memory index."""
        self._index = None
        self._metadata = None
        self._id_set.clear()
