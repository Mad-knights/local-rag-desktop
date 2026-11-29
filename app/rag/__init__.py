"""Retrieval-Augmented Generation (RAG) subsystem."""

from __future__ import annotations

from app.rag.citation_manager import Citation, CitationManager
from app.rag.context_builder import ContextBuilder, estimate_tokens
from app.rag.rag_pipeline import RAGPipeline
from app.rag.retriever import DocumentRetriever
from app.rag.source_reference import (
    RAGResponse,
    SourceReference,
    build_source_references,
    to_display_page_number,
    to_internal_page_index,
)

__all__ = [
    "Citation",
    "CitationManager",
    "ContextBuilder",
    "estimate_tokens",
    "DocumentRetriever",
    "RAGPipeline",
    "RAGResponse",
    "SourceReference",
    "build_source_references",
    "to_display_page_number",
    "to_internal_page_index",
]
