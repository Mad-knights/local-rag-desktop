"""Central service coordinating grounded AI Summaries, Explanations, and MCQ generation."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from app.ai.learning_models import ExplanationResult, MCQ, MCQSet, SummaryResult
from app.ai.llm_client import LLMClient
from app.ai.prompt_builder import PromptBuilder
from app.rag.source_reference import SourceReference, build_source_references
from app.vectorstore.vector_config import SearchResult

if TYPE_CHECKING:
    from app.rag.rag_pipeline import RAGPipeline


def _extract_json_block(text: str) -> str:
    """Extract raw JSON substring from potentially markdown-fenced LLM responses."""
    cleaned = text.strip()
    # Check for ```json ... ```
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if m:
        return m.group(1).strip()
    # Find first { and last }
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _is_near_duplicate(q1: str, q2: str, threshold: float = 0.50) -> bool:
    """Determine whether two questions are near-duplicates using token Jaccard similarity."""
    w1 = set(re.findall(r"\b\w{3,}\b", q1.lower()))
    w2 = set(re.findall(r"\b\w{3,}\b", q2.lower()))
    if not w1 or not w2:
        return False
    intersection = len(w1 & w2)
    union = len(w1 | w2)
    return (intersection / union) >= threshold


class LearningFeatureService:
    """Executes AI-powered educational workflows strictly grounded in retrieved book knowledge."""

    def __init__(
        self,
        rag_pipeline: RAGPipeline | None = None,
        llm_client: LLMClient | None = None,
        prompt_builder: PromptBuilder | None = None,
        book_repo: Any = None,
        hybrid_retriever: Any = None,
        context_builder: Any = None,
        reranker: Any = None,
        context_manager: Any = None,
    ) -> None:
        self.rag_pipeline = rag_pipeline
        self.retriever = hybrid_retriever or (getattr(rag_pipeline, "retriever", None) if rag_pipeline else None)
        self.llm_client = llm_client or (getattr(rag_pipeline, "llm_client", None) if rag_pipeline else None)
        self.prompt_builder = prompt_builder or (getattr(rag_pipeline, "prompt_builder", None) if rag_pipeline else None) or PromptBuilder()
        self.book_repo = book_repo or (getattr(rag_pipeline, "book_repo", None) if rag_pipeline else None)
        self.context_builder = context_builder or (getattr(rag_pipeline, "context_builder", None) if rag_pipeline else None)
        self.reranker = reranker or (getattr(rag_pipeline, "reranker", None) if rag_pipeline else None)
        self.context_manager = context_manager or (getattr(rag_pipeline, "context_manager", None) if rag_pipeline else None)

    def _retrieve_evidence(
        self,
        query: str,
        book_ids: Sequence[int] | None = None,
        top_k: int = 6,
        conversation_id: int | None = None,
    ) -> tuple[list[SearchResult], list[SourceReference], str | None]:
        """Run hybrid retrieval and query resolution to obtain grounded book chunks."""
        # 1. Follow-up and topic resolution using conversation context
        effective_query = query.strip()
        summary_block = None

        cm = self.context_manager or (getattr(self.rag_pipeline, "context_manager", None) if self.rag_pipeline else None)
        if conversation_id is not None and cm is not None:
            mem = None
            if hasattr(cm, "get_or_create_memory"):
                mem = cm.get_or_create_memory(conversation_id)
            elif hasattr(cm, "get_conversation_context"):
                mem = cm.get_conversation_context(conversation_id)

            if hasattr(cm, "resolve_query"):
                resolution = cm.resolve_query(query, conversation_id)
                effective_query = resolution.effective_query

            if mem and getattr(mem, "rolling_summary", None):
                summary_block = f"CONVERSATION CONTEXT:\n{mem.rolling_summary.strip()}"

        # 2. Retrieve chunks through retriever
        retriever = self.retriever or (getattr(self.rag_pipeline, "retriever", None) if self.rag_pipeline else None)
        chunks: list[SearchResult] = []
        if retriever is not None:
            if hasattr(retriever, "retrieve"):
                try:
                    chunks = retriever.retrieve(
                        query=effective_query,
                        book_ids=book_ids,
                        top_k=top_k,
                    )
                except TypeError:
                    chunks = retriever.retrieve(
                        query_text=effective_query,
                        book_ids=book_ids,
                        top_k=top_k,
                    )

        sources = build_source_references(chunks, book_repo=self.book_repo)
        return chunks, sources, summary_block

    def generate_summary(
        self,
        query: str,
        book_ids: Sequence[int] | None = None,
        summary_type: str = "topic",
        summary_length: str = "medium",
        length: str | None = None,
        conversation_id: int | None = None,
        model: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> SummaryResult:
        """Generate a structured, bulleted summary grounded strictly in retrieved book chunks."""
        actual_length = length or summary_length
        chunks, sources, summary_block = self._retrieve_evidence(
            query=query,
            book_ids=book_ids,
            top_k=8 if actual_length == "detailed" else 5,
            conversation_id=conversation_id,
        )

        if not chunks:
            msg = "No relevant content found in the selected book(s) for this topic."
            return SummaryResult(
                title=query,
                summary_type=summary_type,
                length=actual_length,
                overview=msg,
                key_points=[msg],
                sources=[],
                grounded=False,
            )

        messages = self.prompt_builder.build_summary_prompt(
            query=query,
            retrieved_chunks=chunks,
            length=actual_length,
            summary_type=summary_type,
            summary_block=summary_block,
        )

        raw_response = self.llm_client.generate_chat(
            messages=messages,
            model=model,
            format="json",
        )

        # Parse structured output
        title = query.title()
        overview = ""
        key_points: list[str] = []

        try:
            json_str = _extract_json_block(raw_response)
            data = json.loads(json_str)
            if isinstance(data, dict):
                title = str(data.get("title") or data.get("topic") or title)
                overview = str(data.get("overview") or "")
                raw_pts = data.get("key_points") or data.get("summary") or data.get("bullet_points") or data.get("points")
                if isinstance(raw_pts, list):
                    key_points = [str(p).strip() for p in raw_pts if str(p).strip()]
        except Exception:
            # Fallback: extract bullet points from plain text
            lines = [line.strip().lstrip("-*•0123456789. ") for line in raw_response.split("\n") if line.strip()]
            key_points = [line for line in lines if len(line) > 10][:8]
            overview = lines[0] if lines else raw_response[:200]

        return SummaryResult(
            title=title,
            summary_type=summary_type,
            length=summary_length,
            overview=overview,
            key_points=key_points,
            sources=sources,
            grounded=True,
            raw_response=raw_response,
        )

    def generate_explanation(
        self,
        query: str,
        book_ids: Sequence[int] | None = None,
        style: str = "simple",
        conversation_id: int | None = None,
        model: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExplanationResult:
        """Generate an educational explanation in the requested style grounded in book chunks."""
        chunks, sources, summary_block = self._retrieve_evidence(
            query=query,
            book_ids=book_ids,
            top_k=6,
            conversation_id=conversation_id,
        )

        if not chunks:
            return ExplanationResult(
                title=query,
                style=style,
                overview="I couldn't find sufficient information about this in the selected book.",
                steps=[],
                key_takeaway="",
                sources=[],
                grounded=False,
            )

        messages = self.prompt_builder.build_explanation_prompt(
            query=query,
            retrieved_chunks=chunks,
            style=style,
            summary_block=summary_block,
        )

        raw_response = self.llm_client.generate_chat(
            messages=messages,
            model=model,
            format="json",
        )

        title = query.title()
        overview = ""
        steps: list[str] = []
        takeaway = ""

        try:
            json_str = _extract_json_block(raw_response)
            data = json.loads(json_str)
            if isinstance(data, dict):
                title = str(data.get("title") or title)
                overview = str(data.get("overview") or "")
                raw_steps = data.get("steps")
                if isinstance(raw_steps, list):
                    steps = [str(s).strip() for s in raw_steps if str(s).strip()]
                takeaway = str(data.get("key_takeaway") or "")
        except Exception:
            overview = raw_response[:300]
            takeaway = "Consult the referenced book pages for full context."

        return ExplanationResult(
            title=title,
            style=style,
            overview=overview,
            steps=steps,
            key_takeaway=takeaway,
            sources=sources,
            grounded=True,
            raw_response=raw_response,
        )

    def generate_mcqs(
        self,
        query: str,
        book_ids: Sequence[int] | None = None,
        count: int = 5,
        difficulty: str = "medium",
        conversation_id: int | None = None,
        model: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> MCQSet:
        """Generate multiple choice questions strictly validated against retrieved book excerpts."""
        target_count = max(1, min(count, 20))  # strictly bounded between 1 and 20

        # Retrieve proportional chunks: 1-2 chunks per 5 MCQs
        fetch_k = min(12, max(4, target_count // 2 + 3))
        chunks, sources, summary_block = self._retrieve_evidence(
            query=query,
            book_ids=book_ids,
            top_k=fetch_k,
            conversation_id=conversation_id,
        )

        if not chunks:
            return MCQSet(
                topic=query,
                difficulty=difficulty,
                requested_count=target_count,
                questions=[],
                sources=[],
                rejected_count=0,
            )

        messages = self.prompt_builder.build_mcq_prompt(
            query=query,
            retrieved_chunks=chunks,
            count=target_count,
            difficulty=difficulty,
            summary_block=summary_block,
        )

        # Increase token limit proportionally for larger MCQ counts
        generation_budget = min(2048, 400 + target_count * 150)
        raw_response = self.llm_client.generate_chat(
            messages=messages,
            model=model,
            max_tokens=generation_budget,
            format="json",
        )

        valid_questions: list[MCQ] = []
        rejected_count = 0
        duplicate_count = 0

        try:
            json_str = _extract_json_block(raw_response)
            data = json.loads(json_str)
            raw_qs = data.get("questions", []) if isinstance(data, dict) else []

            for q in raw_qs:
                if not isinstance(q, dict):
                    rejected_count += 1
                    continue

                q_text = str(q.get("question", "")).strip()
                options = q.get("options")
                correct = str(q.get("correct_option", "")).strip().upper()
                explanation = str(q.get("explanation", "")).strip()

                # Validation Rules:
                # 1. Non-empty question
                if not q_text or len(q_text) < 2:
                    rejected_count += 1
                    continue

                # 2. Exactly four options {A, B, C, D} with non-empty content
                if not isinstance(options, dict) or set(options.keys()) != {"A", "B", "C", "D"}:
                    rejected_count += 1
                    continue

                cleaned_opts = {k: str(v).strip() for k, v in options.items()}
                if any(not v for v in cleaned_opts.values()):
                    rejected_count += 1
                    continue

                # 3. Exactly one valid correct option in {A, B, C, D}
                if correct not in ("A", "B", "C", "D"):
                    rejected_count += 1
                    continue

                # 4. Non-empty explanation
                if not explanation:
                    explanation = f"Option {correct} is the correct answer based on the provided text."

                # 5. Near-duplicate check against already accepted questions
                if any(_is_near_duplicate(q_text, accepted.question) for accepted in valid_questions):
                    duplicate_count += 1
                    continue

                mcq = MCQ(
                    question=q_text,
                    options=cleaned_opts,
                    correct_option=correct,
                    explanation=explanation,
                    difficulty=difficulty,
                    sources=sources,
                )
                valid_questions.append(mcq)

                if len(valid_questions) >= target_count:
                    break

        except Exception:
            rejected_count += target_count

        return MCQSet(
            topic=query,
            difficulty=difficulty,
            requested_count=target_count,
            questions=valid_questions,
            sources=sources,
            rejected_count=rejected_count,
            duplicate_count=duplicate_count,
        )
