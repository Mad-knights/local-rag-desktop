"""Memory selection, budgeting, and token-aware context pruning for local LLM inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.memory.models import ConversationMemory


def _estimate_tokens(text: str) -> int:
    """Heuristic token estimate (~4 characters per token)."""
    return max(1, len(text) // 4)


@dataclass(frozen=True, slots=True)
class MemoryBudgetConfig:
    """Configurable token limits allocated across RAG and conversational components."""

    total_context_window: int = 3072
    reserved_generation_tokens: int = 512
    max_document_tokens: int = 1500
    max_system_prompt_tokens: int = 350
    max_memory_tokens: int = 600
    max_recent_turns: int = 4


@dataclass(slots=True)
class SelectedMemoryContext:
    """Selected conversation memory components fitting within the configured token budget."""

    summary_block: str
    selected_turns: list[dict[str, str]]
    tracked_topic: str
    total_memory_tokens: int
    truncated_turns_count: int = 0


class MemoryTokenManager:
    """Selects, budgets, and prunes conversation memory to prevent LLM context exhaustion."""

    def __init__(self, config: MemoryBudgetConfig | None = None) -> None:
        self.config = config or MemoryBudgetConfig()

    def select_memory(
        self,
        memory: ConversationMemory | None,
        conversation_history: Sequence[dict[str, str]] | None,
        current_query: str,
        custom_budget: int | None = None,
    ) -> SelectedMemoryContext:
        """Select the most relevant conversational history and summary fitting within the token budget.

        Args:
            memory: Active structured conversation memory state.
            conversation_history: Full list of message turn dicts.
            current_query: Current user question.
            custom_budget: Optional override for memory token allocation.
        """
        budget = custom_budget if custom_budget is not None else self.config.max_memory_tokens

        # 1. Build summary block
        summary_text = ""
        summary_tokens = 0
        if memory and memory.rolling_summary:
            summary_text = f"CONVERSATION CONTEXT & SUMMARY:\n{memory.rolling_summary.strip()}"
            summary_tokens = _estimate_tokens(summary_text)

        # If summary alone exceeds half budget, truncate summary lines
        if summary_tokens > budget // 2:
            lines = summary_text.split("\n")
            truncated_lines = lines[:3]
            summary_text = "\n".join(truncated_lines)
            summary_tokens = _estimate_tokens(summary_text)

        remaining_budget = max(50, budget - summary_tokens)

        # 2. Select recent conversation turns in reverse order
        all_turns = list(conversation_history) if conversation_history else []
        selected_reversed: list[dict[str, str]] = []
        turns_tokens = 0
        truncated_count = 0

        # We take at most max_recent_turns
        candidate_turns = all_turns[-self.config.max_recent_turns:]

        for turn in reversed(candidate_turns):
            content = turn.get("content", "")
            cost = _estimate_tokens(content) + 6  # include overhead for role tags

            if turns_tokens + cost <= remaining_budget:
                selected_reversed.append(turn)
                turns_tokens += cost
            else:
                truncated_count += 1

        selected_turns = list(reversed(selected_reversed))
        truncated_count += max(0, len(all_turns) - len(candidate_turns))

        topic = memory.current_topic if memory else ""
        total_tokens = summary_tokens + turns_tokens

        return SelectedMemoryContext(
            summary_block=summary_text,
            selected_turns=selected_turns,
            tracked_topic=topic,
            total_memory_tokens=total_tokens,
            truncated_turns_count=truncated_count,
        )
