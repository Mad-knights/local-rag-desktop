"""Custom exception hierarchy for the local vector store."""

from __future__ import annotations


class VectorStoreError(RuntimeError):
    """Base exception for all vector database errors."""


class VectorDimensionMismatchError(VectorStoreError):
    """Raised when an input vector's dimensions do not match the index dimensions."""


class InvalidVectorDataError(VectorStoreError):
    """Raised when vector data contains NaN, infinity, or invalid data types."""


class CorruptedIndexError(VectorStoreError):
    """Raised when a saved FAISS index or its metadata cannot be parsed or loaded."""


class IndexNotFoundError(VectorStoreError):
    """Raised when an operation requires an index that has not been created or saved."""
