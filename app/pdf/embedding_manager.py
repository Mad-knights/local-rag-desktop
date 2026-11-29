"""Local embedding model management and vector generation using Transformers and PyTorch."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.database.models import BookChunk, ChunkEmbedding


class EmbeddingError(RuntimeError):
    """Raised when local embedding loading or generation fails."""


class ModelNotFoundError(EmbeddingError):
    """Raised when model files cannot be found locally or loaded."""


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


@dataclass(frozen=True, slots=True)
class EmbeddingModelConfig:
    """Configuration for local embedding model loading and inference."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"  # cpu or cuda
    batch_size: int = 16
    dimensions: int = 384
    model_version: str = "1.0.0"


class LocalEmbeddingManager:
    """Manages downloading, local storage, offline loading, and inference of embedding models.

    Designed for lightweight CPU-first execution (preserving RTX 3050 VRAM for local LLMs).
    Uses AutoTokenizer and AutoModel with mean pooling and L2 normalization,
    matching SentenceTransformers standard embeddings.
    """

    def __init__(
        self,
        models_dir: Path,
        config: EmbeddingModelConfig | None = None,
        model_instance: Any = None,  # for dependency injection / mocking in tests
    ) -> None:
        self._models_dir = models_dir
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._config = config or EmbeddingModelConfig()
        self._tokenizer: Any = None
        self._model: Any = model_instance
        self._is_loaded = model_instance is not None

    @property
    def config(self) -> EmbeddingModelConfig:
        return self._config

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def local_model_path(self) -> Path:
        """Path to the specific model folder inside models_dir."""
        # Sanitize model name for directory path
        clean_name = self._config.model_name.replace("/", "__")
        return self._models_dir / clean_name

    def load_model(self, offline_only: bool = False) -> None:
        """Load the embedding model and tokenizer into memory.

        If offline_only is True, checks local directory first and refuses online fallback.
        """
        if self._is_loaded and self._model is not None:
            return

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise EmbeddingError(
                f"Missing required embedding dependencies: {exc}"
            ) from exc

        model_path = self.local_model_path

        # If local files exist, load offline from disk
        if model_path.exists() and any(model_path.iterdir()):
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    str(model_path), local_files_only=True
                )
                self._model = AutoModel.from_pretrained(
                    str(model_path), local_files_only=True
                )
                self._model.to(self._config.device)
                self._model.eval()
                self._is_loaded = True
                return
            except Exception as exc:
                if offline_only:
                    raise ModelNotFoundError(
                        f"Failed to load local model from {model_path}: {exc}"
                    ) from exc

        if offline_only:
            raise ModelNotFoundError(
                f"Model files not found in local path '{model_path}' and offline_only=True."
            )

        # Download and cache locally
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self._config.model_name)
            self._model = AutoModel.from_pretrained(self._config.model_name)

            # Save locally for future 100% offline usage
            model_path.mkdir(parents=True, exist_ok=True)
            self._tokenizer.save_pretrained(str(model_path))
            self._model.save_pretrained(str(model_path))

            self._model.to(self._config.device)
            self._model.eval()
            self._is_loaded = True
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to download/load embedding model '{self._config.model_name}': {exc}"
            ) from exc

    def generate_embedding(self, text: str) -> list[float]:
        """Generate a single embedding vector for *text*."""
        if not text or not text.strip():
            # Zero-vector for empty text to handle degenerate chunks safely
            return [0.0] * self._config.dimensions

        embeddings = self.generate_embeddings_batch([text])
        return embeddings[0]

    def generate_embeddings_batch(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate numerical embedding vectors for a list of texts using batch inference."""
        if not texts:
            return []

        if not self._is_loaded or self._model is None:
            self.load_model()

        # Handle mocked model instances during unit testing
        if hasattr(self._model, "encode"):
            # Mock or SentenceTransformer interface
            results = self._model.encode(list(texts))
            return [
                list(map(float, vec.tolist() if hasattr(vec, "tolist") else vec))
                for vec in results
            ]

        import torch
        import torch.nn.functional as F

        all_vectors: list[list[float]] = []
        batch_size = max(1, self._config.batch_size)

        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            # Replace empty strings with single space to avoid tokenizer errors
            clean_batch = [t if t.strip() else " " for t in batch]

            with torch.no_grad():
                encoded_input = self._tokenizer(
                    clean_batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded_input = {
                    k: v.to(self._config.device) for k, v in encoded_input.items()
                }

                model_output = self._model(**encoded_input)
                # Mean pooling
                token_embeddings = model_output[0]  # First element contains hidden state
                attention_mask = encoded_input["attention_mask"].unsqueeze(-1).expand(
                    token_embeddings.size()
                ).float()
                sum_embeddings = torch.sum(token_embeddings * attention_mask, 1)
                sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
                pooled = sum_embeddings / sum_mask

                # L2 normalize
                normalized = F.normalize(pooled, p=2, dim=1)
                vectors = normalized.cpu().tolist()

                for orig_t, vec in zip(batch, vectors):
                    if not orig_t.strip():
                        all_vectors.append([0.0] * len(vec))
                    else:
                        all_vectors.append(vec)

        return all_vectors

    def embed_chunks(
        self,
        chunks: Sequence[BookChunk],
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[ChunkEmbedding]:
        """Convert a sequence of :class:`BookChunk` into :class:`ChunkEmbedding` records."""
        if not chunks:
            return []

        embeddings: list[ChunkEmbedding] = []
        total_chunks = len(chunks)
        batch_size = max(1, self._config.batch_size)
        now = _now_utc()

        for idx in range(0, total_chunks, batch_size):
            if cancel_check is not None and cancel_check():
                break

            batch = chunks[idx : idx + batch_size]
            texts = [c.chunk_text for c in batch]
            vectors = self.generate_embeddings_batch(texts)

            for chunk, vec in zip(batch, vectors):
                assert chunk.id is not None, "Cannot embed a chunk without an ID"
                embeddings.append(
                    ChunkEmbedding(
                        id=None,
                        chunk_id=chunk.id,
                        model_name=self._config.model_name,
                        model_version=self._config.model_version,
                        dimensions=len(vec),
                        vector=vec,
                        created_at=now,
                    )
                )

            if progress_callback is not None:
                progress_callback(min(idx + len(batch), total_chunks), total_chunks)

        return embeddings
