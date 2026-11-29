"""Local Cross-Encoder reranker running on CPU to rescore retrieval candidates."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.vectorstore.vector_config import SearchResult

logger = logging.getLogger(__name__)


class LocalReranker:
    """Optional cross-encoder reranker rescoring hybrid/dense retrieval candidates on CPU.

    Hardware rule: strictly executed on CPU to preserve 4 GB GPU VRAM for the Ollama LLM.
    Uses lazy loading and provides graceful fallback to original ordering if the model
    is not installed, not cached, or fails to initialize.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        cache_dir: Path | None = None,
        device: str = "cpu",
        enabled: bool = True,
        model_instance: Any = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.device = device
        self.enabled = enabled
        self._model: Any = model_instance
        self._load_attempted: bool = model_instance is not None

    def is_available(self) -> bool:
        """Check if reranker model is loaded and ready."""
        if not self.enabled:
            return False
        if self._model is not None:
            return True
        self._ensure_loaded()
        return self._model is not None

    def _ensure_loaded(self) -> None:
        """Lazily load cross-encoder model on CPU."""
        if self._load_attempted or not self.enabled:
            return
        self._load_attempted = True

        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            kwargs: dict[str, Any] = {"device": self.device}
            if self.cache_dir is not None:
                kwargs["cache_folder"] = str(self.cache_dir)

            self._model = CrossEncoder(self.model_name, **kwargs)
            logger.info("Local cross-encoder %s successfully loaded on %s", self.model_name, self.device)
        except Exception as exc:
            logger.warning("Could not load cross-encoder model %s: %s (falling back to RRF/hybrid ordering)", self.model_name, exc)
            self._model = None

    def rerank(
        self,
        query: str,
        results: Sequence[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Rescore and rerank retrieval candidates using the cross-encoder.

        If model is unavailable or disabled, returns results unchanged (truncated to top_k).
        """
        if not results:
            return []

        limit = top_k if top_k is not None else len(results)

        if not self.enabled:
            return list(results)[:limit]

        self._ensure_loaded()
        if self._model is None:
            return list(results)[:limit]

        try:
            pairs = [[query, r.original_chunk_text] for r in results]
            scores = self._model.predict(pairs)

            scored_results: list[tuple[SearchResult, float]] = []
            for r, score in zip(results, scores):
                r.rerank_score = float(score)
                r.retrieval_method = "reranked"
                scored_results.append((r, float(score)))

            # Sort descending by cross-encoder score
            scored_results.sort(key=lambda x: x[1], reverse=True)
            return [r for r, _ in scored_results][:limit]

        except Exception as exc:
            logger.warning("Cross-encoder reranking failed: %s; returning original ranking", exc)
            return list(results)[:limit]
