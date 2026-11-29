"""Prompt construction for document-grounded RAG conversations."""

from __future__ import annotations

from enum import Enum
from typing import Sequence

from app.vectorstore.vector_config import SearchResult


class AnswerStyle(str, Enum):
    """Answer style formats requested by the user."""

    CONCISE = "concise"
    DETAILED = "detailed"
    BEGINNER = "beginner"
    ACADEMIC = "academic"


DEFAULT_SYSTEM_PROMPT = """You are a Personal Local AI Book Assistant.

Your primary responsibility is to answer questions using the provided excerpts retrieved from the user's locally stored PDF books.

STRICT RULES:
1. Use the retrieved document excerpts as your primary and authoritative source.
2. Do not invent facts, page numbers, quotations, definitions, or explanations that are not supported by the provided context.
3. If the answer cannot be found in the retrieved excerpts, clearly state:
   "I couldn't find sufficient information about this in the selected book."
4. Distinguish between information explicitly stated in the document and reasonable interpretations.
5. When answering, explain concepts clearly and naturally.
6. When appropriate, combine information from multiple retrieved excerpts.
7. Cite the original PDF page numbers or source tags [S1], [S2] for factual claims.
8. Never fabricate citations.
9. If multiple books are selected, identify which book each piece of information comes from.
10. If the user asks a general question unrelated to their books, explain that the answer is outside the retrieved document context rather than pretending the book contains that information.

ANSWER FORMAT:
Provide:
- A direct answer.
- A clear explanation.
- Relevant bullet points when appropriate.
- Source citations in the format:
  [S1] or [Book Title, Page 12]
For page ranges:
  [Book Title, Pages 12–14]

Do not include citations unless the retrieved context actually supports them."""


class PromptBuilder:
    """Builds structured messages (system, history, document context, user query) for Ollama."""

    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> None:
        self.system_prompt = system_prompt

    def format_context_chunk(self, result: SearchResult, index: int) -> str:
        """Format a single retrieved search result into an excerpt block with source identifier [S{index}]."""
        page_str = (
            f"Page {result.start_page}"
            if result.start_page == result.end_page
            else f"Pages {result.start_page}–{result.end_page}"
        )
        return (
            f"--- [S{index}] EXCERPT {index} ---\n"
            f"Book: {result.book_title}\n"
            f"Location: {page_str}\n"
            f"Content:\n{result.original_chunk_text.strip()}\n"
        )

    def build_context_block(self, search_results: Sequence[SearchResult]) -> str:
        """Combine multiple search results into a single context section."""
        if not search_results:
            return "No relevant excerpts found in the selected documents."

        blocks = [
            self.format_context_chunk(res, i + 1)
            for i, res in enumerate(search_results)
        ]
        return "RETRIEVED DOCUMENT EXCERPTS:\n\n" + "\n".join(blocks)

    def build_messages(
        self,
        user_question: str,
        retrieved_chunks: Sequence[SearchResult],
        conversation_history: list[dict[str, str]] | None = None,
        max_history_turns: int = 4,
        style: AnswerStyle | str = AnswerStyle.DETAILED,
        intent_guidance: str | None = None,
        summary_block: str | None = None,
    ) -> list[dict[str, str]]:
        """Assemble the complete prompt message list ready for Ollama /api/chat."""
        # Determine style instruction
        style_val = style.value if isinstance(style, AnswerStyle) else str(style).lower()
        style_prompt = ""
        if style_val == AnswerStyle.CONCISE.value:
            style_prompt = "\n\nSTYLE INSTRUCTION: Provide a direct, concise response. Focus on key facts without unnecessary elaboration."
        elif style_val == AnswerStyle.BEGINNER.value:
            style_prompt = "\n\nSTYLE INSTRUCTION: Explain in simple, beginner-friendly terms. Avoid unexplained jargon and use intuitive analogies."
        elif style_val == AnswerStyle.ACADEMIC.value:
            style_prompt = "\n\nSTYLE INSTRUCTION: Use formal academic tone and precise terminology. Analyze underlying principles and trade-offs systematically."
        else:
            style_prompt = "\n\nSTYLE INSTRUCTION: Provide a comprehensive, detailed explanation with clear structured points."

        system_content = self.system_prompt + style_prompt
        if summary_block and summary_block.strip():
            system_content += f"\n\n{summary_block.strip()}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_content}
        ]

        # Append recent conversation history if provided
        if conversation_history:
            recent_turns = conversation_history[-max_history_turns:]
            for turn in recent_turns:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        # Build final user turn containing retrieved excerpts and query
        context_text = self.build_context_block(retrieved_chunks)
        intent_extra = f"\n\nGUIDANCE: {intent_guidance}" if intent_guidance else ""

        user_turn_content = (
            f"{context_text}\n\n"
            f"USER QUESTION: {user_question.strip()}{intent_extra}\n\n"
            f"Please answer the user question thoroughly and accurately using ONLY the document excerpts above. "
            f"Cite pages like [Book Title, Page X] or source tags like [S1]."
        )
        messages.append({"role": "user", "content": user_turn_content})

        return messages

    def build_summary_prompt(
        self,
        query: str,
        retrieved_chunks: Sequence[SearchResult],
        length: str = "medium",
        summary_type: str = "topic",
        summary_block: str | None = None,
    ) -> list[dict[str, str]]:
        """Construct messages for generating a strictly grounded structured summary."""
        bullet_range = "5-8"
        if length == "short":
            bullet_range = "3-5"
        elif length == "detailed":
            bullet_range = "8-15"

        system_content = (
            "You are an educational AI learning assistant specializing in book summarization.\n"
            "Your task is to summarize the provided book excerpts accurately and concisely.\n\n"
            "STRICT RULES:\n"
            "1. Use ONLY the provided document excerpts as evidence. Do NOT use outside knowledge.\n"
            "2. Do NOT invent facts or concepts not found in the context.\n"
            "3. If the context is insufficient to provide a meaningful summary, state that clearly.\n"
            "4. Output your response strictly in valid JSON matching this schema:\n"
            "{\n"
            '  "type": "summary",\n'
            '  "title": "Topic or Section Title",\n'
            '  "overview": "A concise 1-2 sentence high-level overview",\n'
            f'  "key_points": ["Point 1", "Point 2", ...]  // Aim for {bullet_range} bullet points\n'
            "}"
        )
        if summary_block and summary_block.strip():
            system_content += f"\n\n{summary_block.strip()}"

        context_text = self.build_context_block(retrieved_chunks)
        user_content = (
            f"{context_text}\n\n"
            f"REQUEST: Generate a {length} {summary_type} summary for: '{query.strip()}'.\n"
            f"Provide approximately {bullet_range} key takeaway bullet points based strictly on the excerpts above. "
            f"Output ONLY valid JSON."
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def build_explanation_prompt(
        self,
        query: str,
        retrieved_chunks: Sequence[SearchResult],
        style: str = "simple",
        summary_block: str | None = None,
    ) -> list[dict[str, str]]:
        """Construct messages for generating an educational explanation in the requested style."""
        style_guide = "Explain simply and intuitively like for a beginner, avoiding unexplained jargon."
        if style == "detailed":
            style_guide = "Provide a thorough, comprehensive technical explanation covering principles and mechanisms."
        elif style == "step_by_step" or style == "step-by-step":
            style_guide = "Structure the explanation as sequential, numbered logical steps showing how the concept works."
        elif style == "example_based" or style == "example-based":
            style_guide = "Emphasize concrete practical examples and walk-throughs supported by the text."
        elif style == "exam_oriented" or style == "exam-oriented":
            style_guide = "Focus on high-yield testable points, precise definitions, formulas, and critical distinctions."

        system_content = (
            "You are an educational AI tutor specializing in clear concept explanations.\n"
            f"Style goal: {style_guide}\n\n"
            "STRICT RULES:\n"
            "1. Explain the topic using ONLY the provided book excerpts. Do NOT hallucinate facts.\n"
            "2. If the excerpts do not contain enough information to explain this topic, state that clearly.\n"
            "3. Output your response strictly in valid JSON matching this schema:\n"
            "{\n"
            '  "type": "explanation",\n'
            '  "title": "Topic Title",\n'
            '  "overview": "Clear 2-3 sentence introductory explanation",\n'
            '  "steps": ["Step or Sub-concept 1", "Step or Sub-concept 2", ...],\n'
            '  "key_takeaway": "The single most important core idea to remember"\n'
            "}"
        )
        if summary_block and summary_block.strip():
            system_content += f"\n\n{summary_block.strip()}"

        context_text = self.build_context_block(retrieved_chunks)
        user_content = (
            f"{context_text}\n\n"
            f"REQUEST: Explain '{query.strip()}' in '{style}' style based strictly on the excerpts above.\n"
            f"Output ONLY valid JSON."
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def build_mcq_prompt(
        self,
        query: str,
        retrieved_chunks: Sequence[SearchResult],
        count: int = 5,
        difficulty: str = "medium",
        summary_block: str | None = None,
    ) -> list[dict[str, str]]:
        """Construct messages for generating multiple choice questions strictly grounded in book text."""
        difficulty_desc = "requires connecting 2 concepts from the text"
        diff_lower = difficulty.lower()
        if diff_lower == "easy":
            difficulty_desc = "directly stated in the text"
        elif diff_lower == "hard":
            difficulty_desc = "requires deeper reasoning based strictly on the text"

        system_content = (
            "You are an expert assessment designer creating multiple choice questions for study.\n\n"
            "STRICT GROUNDING RULES:\n"
            "1. EVERY question must be answerable using ONLY the provided document excerpts.\n"
            "2. Do NOT use outside knowledge.\n"
            "3. Do NOT create questions if the context does not support a definitive, unambiguous answer.\n"
            "4. If the context is only sufficient for fewer questions than requested, generate ONLY that number.\n"
            "5. Each question MUST have exactly four options: 'A', 'B', 'C', and 'D'.\n"
            "6. 'correct_option' MUST be exactly one of: 'A', 'B', 'C', or 'D'.\n"
            "7. Output your response strictly in valid JSON matching this schema:\n"
            "{\n"
            '  "type": "mcq_set",\n'
            '  "questions": [\n'
            "    {\n"
            '      "question": "Question text?",\n'
            '      "options": {\n'
            '        "A": "Option text",\n'
            '        "B": "Option text",\n'
            '        "C": "Option text",\n'
            '        "D": "Option text"\n'
            "      },\n"
            '      "correct_option": "A",\n'
            '      "explanation": "Clear explanation referencing the text."\n'
            "    }\n"
            "  ]\n"
            "}"
        )
        if summary_block and summary_block.strip():
            system_content += f"\n\n{summary_block.strip()}"

        context_text = self.build_context_block(retrieved_chunks)
        user_content = (
            f"{context_text}\n\n"
            f"REQUEST: Generate up to {count} {difficulty} difficulty MCQs ({difficulty_desc}) about '{query.strip()}'.\n"
            f"Ensure every question has 4 distinct options and one unambiguously correct answer derived strictly from the text. "
            f"Output ONLY valid JSON."
        )

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]


def build_summary_prompt(
    query: str,
    context: Sequence[SearchResult] | str,
    length: str = "medium",
    summary_type: str = "topic",
    summary_block: str | None = None,
) -> str:
    """Build a summary generation prompt string."""
    builder = PromptBuilder()
    if isinstance(context, str):
        bullet_range = "5-8"
        if length == "short":
            bullet_range = "3-5"
        elif length == "detailed":
            bullet_range = "8-15"
        return (
            f"You are an educational AI learning assistant specializing in book summarization.\n"
            f"Summary schema:\n"
            f'{{"bullet_points": ["Point 1", ...], "key_points": ["Point 1", ...], "overview": "..."}}\n'
            f"Target: approximately {bullet_range} bullet points.\n"
            f"Topic: {query}\n"
            f"Context:\n{context}\n"
        )
    msgs = builder.build_summary_prompt(
        query=query,
        retrieved_chunks=context,
        length=length,
        summary_type=summary_type,
        summary_block=summary_block,
    )
    return "\n\n".join(m["content"] for m in msgs)


def build_explanation_prompt(
    query: str,
    context: Sequence[SearchResult] | str,
    style: str = "simple",
    summary_block: str | None = None,
) -> str:
    """Build an explanation generation prompt string."""
    builder = PromptBuilder()
    if isinstance(context, str):
        return (
            f"You are an educational AI tutor explaining concepts in '{style}' style.\n"
            f'Schema: {{"overview": "...", "steps": ["..."], "key_takeaway": "..."}}\n'
            f"Topic: {query}\n"
            f"Context:\n{context}\n"
        )
    msgs = builder.build_explanation_prompt(
        query=query,
        retrieved_chunks=context,
        style=style,
        summary_block=summary_block,
    )
    return "\n\n".join(m["content"] for m in msgs)


def build_mcq_prompt(
    query: str,
    context: Sequence[SearchResult] | str,
    count: int = 5,
    difficulty: str = "medium",
    summary_block: str | None = None,
) -> str:
    """Build an MCQ generation prompt string."""
    builder = PromptBuilder()
    if isinstance(context, str):
        return (
            f"Generate {count} {difficulty} MCQs about '{query}'.\n"
            f'Schema: {{"questions": [{{"question": "...", "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}}, "correct_option": "A", "explanation": "..."}}]}}\n'
            f"Context:\n{context}\n"
        )
    msgs = builder.build_mcq_prompt(
        query=query,
        retrieved_chunks=context,
        count=count,
        difficulty=difficulty,
        summary_block=summary_block,
    )
    return "\n\n".join(m["content"] for m in msgs)
