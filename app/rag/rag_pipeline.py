"""End-to-end Retrieval-Augmented Generation (RAG) pipeline orchestrator with hybrid search and diagnostics."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator, Sequence
from typing import Any

from app.ai.llm_client import LLMClient
from app.ai.prompt_builder import AnswerStyle, PromptBuilder
from app.memory.context_manager import ConversationContextManager
from app.memory.models import ConversationMemory
from app.memory.token_manager import MemoryTokenManager, SelectedMemoryContext
from app.rag.citation_manager import Citation, CitationManager
from app.rag.context_builder import ContextBuilder
from app.rag.hybrid_retriever import HybridRetriever, RetrievalMode
from app.rag.query_understanding import QueryIntent, QueryUnderstanding
from app.rag.reranker import LocalReranker
from app.rag.retriever import DocumentRetriever
from app.rag.source_reference import (
    RAGResponse,
    SourceReference,
    build_source_references,
)
from app.rag.source_validator import CitationValidationResult, SourceValidator
from app.vectorstore.vector_config import SearchResult


class RAGPipeline:
    """Coordinates query analysis, hybrid retrieval, reranking, context building, prompt assembly, and LLM execution."""

    def __init__(
        self,
        retriever: DocumentRetriever | HybridRetriever,
        llm_client: LLMClient,
        context_builder: ContextBuilder | None = None,
        prompt_builder: PromptBuilder | None = None,
        query_understanding: QueryUnderstanding | None = None,
        reranker: LocalReranker | None = None,
        source_validator: SourceValidator | None = None,
        context_manager: ConversationContextManager | None = None,
        token_manager: MemoryTokenManager | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.context_builder = context_builder or ContextBuilder()
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.query_understanding = query_understanding or QueryUnderstanding()
        self.reranker = reranker or LocalReranker(enabled=False)
        self.source_validator = source_validator or SourceValidator()
        self.context_manager = context_manager
        self.token_manager = token_manager or MemoryTokenManager()

        # Last diagnostic trace dictionary for UI inspection
        self.last_diagnostics: dict[str, Any] = {}

    def prepare_rag_request(
        self,
        question: str,
        book_ids: Sequence[int] | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        retrieval_mode: str = "hybrid",
        use_reranker: bool = False,
        answer_style: AnswerStyle | str = AnswerStyle.DETAILED,
        expand_neighbors: bool = True,
        conversation_id: int | None = None,
    ) -> tuple[list[dict[str, str]], list[Citation], list[SearchResult]]:
        """Run intelligent query understanding, hybrid retrieval, optional reranking, and prompt assembly.

        Returns:
            (messages, citations, raw_results)
        """
        start_time = time.perf_counter()

        # 0. Conversation Memory & Follow-up Resolution
        memory: ConversationMemory | None = None
        if conversation_id is not None and self.context_manager is not None:
            memory = self.context_manager.get_or_create_memory(conversation_id)

        # 1. Query Understanding & Decomposition
        analysis = self.query_understanding.analyze(
            query=question,
            conversation_history=conversation_history,
            memory=memory,
        )

        effective_query = analysis.effective_query
        effective_k = top_k or 5

        # Memory budgeting & selection
        selected_memory = self.token_manager.select_memory(
            memory=memory,
            conversation_history=conversation_history,
            current_query=effective_query,
        )

        # 2. Candidate Retrieval
        retrieval_start = time.perf_counter()
        raw_results: list[SearchResult] = []

        if isinstance(self.retriever, HybridRetriever):
            if len(analysis.sub_queries) > 1 and analysis.intent in (QueryIntent.COMPARISON, QueryIntent.MULTI_HOP):
                raw_results = self.retriever.retrieve_multi_query(
                    sub_queries=analysis.sub_queries,
                    top_k=effective_k * 2,
                    book_ids=book_ids,
                    mode=retrieval_mode,
                )
            else:
                raw_results = self.retriever.retrieve(
                    query_text=effective_query,
                    top_k=effective_k * 2 if use_reranker else effective_k,
                    min_similarity=min_similarity,
                    book_ids=book_ids,
                    mode=retrieval_mode,
                )
        else:
            # Fallback to standard DocumentRetriever
            raw_results = self.retriever.retrieve(
                query_text=effective_query,
                top_k=effective_k * 2 if use_reranker else effective_k,
                min_similarity=min_similarity,
                book_ids=book_ids,
            )

        retrieval_duration_ms = (time.perf_counter() - retrieval_start) * 1000.0

        # 3. Optional Local Reranking (CPU)
        rerank_start = time.perf_counter()
        rerank_duration_ms = 0.0
        if use_reranker and raw_results and self.reranker.enabled:
            raw_results = self.reranker.rerank(
                query=effective_query,
                results=raw_results,
                top_k=effective_k,
            )
            rerank_duration_ms = (time.perf_counter() - rerank_start) * 1000.0
        else:
            raw_results = raw_results[:effective_k]

        # 4. Context Construction with Boundary Neighbor Expansion
        context_chunks = self.context_builder.build_context(
            results=raw_results,
            page_range=analysis.page_range,
            expand_neighbors=expand_neighbors,
        )

        # 5. Extract Citations
        citations = CitationManager.from_search_results(context_chunks)

        # 6. Intent-specific prompt instructions
        intent_guidance = ""
        if analysis.intent == QueryIntent.COMPARISON:
            intent_guidance = "Structure the answer to compare and contrast the concepts clearly, identifying similarities, key differences, and trade-offs."
        elif analysis.intent == QueryIntent.SUMMARY:
            intent_guidance = "Structure your response as an executive summary followed by structured bullet points of main takeaways."
        elif analysis.intent == QueryIntent.EXAMPLE_REQUEST:
            intent_guidance = "Include concrete practical examples, code snippets, or demonstrations where supported by the text."
        elif analysis.intent == QueryIntent.PAGE_OR_CHAPTER_SPECIFIC and analysis.page_range:
            p = analysis.page_range
            intent_guidance = f"Focus specifically on information located on pages {p.start_page}–{p.end_page}."

        # 7. Prompt Assembly with Selected Memory & Rolling Summary
        messages = self.prompt_builder.build_messages(
            user_question=effective_query,
            retrieved_chunks=context_chunks,
            conversation_history=selected_memory.selected_turns,
            style=answer_style,
            intent_guidance=intent_guidance,
            summary_block=selected_memory.summary_block,
        )

        total_duration_ms = (time.perf_counter() - start_time) * 1000.0

        # Record diagnostic trace
        self.last_diagnostics = {
            "query": {
                "original": question,
                "effective": effective_query,
                "intent": analysis.intent.value,
                "is_follow_up": analysis.is_follow_up,
                "is_topic_change": analysis.is_topic_change,
                "resolution_confidence": analysis.resolution_confidence,
                "referenced_entities": analysis.referenced_entities,
                "page_range": f"{analysis.page_range.start_page}-{analysis.page_range.end_page}" if analysis.page_range else None,
                "sub_queries": analysis.sub_queries,
            },
            "memory": {
                "conversation_id": conversation_id,
                "current_topic": memory.current_topic if memory else "",
                "previous_topic": memory.previous_topic if memory else "",
                "rolling_summary": memory.rolling_summary if memory else "",
                "memory_tokens": selected_memory.total_memory_tokens,
                "selected_turns_count": len(selected_memory.selected_turns),
                "truncated_turns_count": selected_memory.truncated_turns_count,
            },
            "retrieval": {
                "mode": retrieval_mode,
                "reranker_used": use_reranker,
                "duration_ms": round(retrieval_duration_ms, 2),
                "rerank_duration_ms": round(rerank_duration_ms, 2),
                "total_candidates": len(raw_results),
                "selected_context_chunks": len(context_chunks),
            },
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "book_id": c.book_id,
                    "book": c.book_title,
                    "pages": f"{c.start_page}" if c.start_page == c.end_page else f"{c.start_page}–{c.end_page}",
                    "start_page": c.start_page,
                    "end_page": c.end_page,
                    "method": getattr(c, "retrieval_method", "dense"),
                    "similarity_score": round(c.similarity_score, 4),
                    "dense_score": round(c.dense_score, 4) if getattr(c, "dense_score", None) is not None else None,
                    "lexical_score": round(c.lexical_score, 4) if getattr(c, "lexical_score", None) is not None else None,
                    "rerank_score": round(c.rerank_score, 4) if getattr(c, "rerank_score", None) is not None else None,
                    "snippet": c.original_chunk_text[:120] + "...",
                    "pdf_path": getattr(c, "pdf_path", ""),
                }
                for c in context_chunks
            ],
            "total_prep_ms": round(total_duration_ms, 2),
        }

        # Build deduplicated, validated source references
        book_repo = getattr(self.retriever, "book_repo", getattr(self.retriever, "_repo", None))
        sources = build_source_references(context_chunks, book_repo=book_repo)
        self.last_diagnostics["sources"] = [s.to_dict() for s in sources]
        self.last_sources = sources
        self.last_context_chunks = context_chunks

        return messages, citations, context_chunks

    def create_rag_response(
        self,
        answer: str,
        sources: Sequence[SourceReference] | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> RAGResponse:
        """Construct a structured RAG response object with verified sources."""
        src_list = list(sources) if sources is not None else getattr(self, "last_sources", [])
        diag = diagnostics if diagnostics is not None else dict(self.last_diagnostics)
        return RAGResponse(
            answer=answer,
            sources=src_list,
            diagnostics=diag,
        )

    def stream_answer(
        self,
        question: str,
        book_ids: Sequence[int] | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        retrieval_mode: str = "hybrid",
        use_reranker: bool = False,
        answer_style: AnswerStyle | str = AnswerStyle.DETAILED,
        expand_neighbors: bool = True,
        conversation_id: int | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[Generator[str, None, None], list[Citation]]:
        """Prepare prompt and stream tokens from the local LLM.

        Returns:
            (token_generator, citations)
        """
        messages, citations, context_chunks = self.prepare_rag_request(
            question=question,
            book_ids=book_ids,
            top_k=top_k,
            min_similarity=min_similarity,
            conversation_history=conversation_history,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
            answer_style=answer_style,
            expand_neighbors=expand_neighbors,
            conversation_id=conversation_id,
        )

        generator = self.llm_client.stream_chat(
            messages=messages,
            model=model,
            temperature=temperature,
            cancel_check=cancel_check,
        )

        return generator, citations

    def update_conversation_memory(
        self,
        conversation_id: int,
        user_query: str,
        assistant_response: str,
        citations: Sequence[Citation] | None = None,
    ) -> ConversationMemory | None:
        """Update conversation memory with newly completed exchange and persist to SQLite."""
        if self.context_manager is not None:
            return self.context_manager.update_after_turn(
                conversation_id=conversation_id,
                user_query=user_query,
                assistant_response=assistant_response,
                citations=citations,
            )
        return None

    def validate_answer_citations(
        self,
        answer_text: str,
        context_chunks: Sequence[SearchResult],
    ) -> CitationValidationResult:
        """Validate and ground answer citations against the retrieved chunks."""
        val_result = self.source_validator.validate_citations(answer_text, context_chunks)
        self.last_diagnostics["validation"] = {
            "total_citations": val_result.total_citations,
            "valid_citations": len(val_result.valid_citations),
            "invalid_citations": val_result.invalid_citations,
            "grounding_score": round(val_result.grounding_score, 2),
        }
        return val_result
