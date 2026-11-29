"""Local AI and Ollama LLM integration package."""

from __future__ import annotations

from app.ai.ai_errors import (
    AIError,
    GenerationCancelledError,
    InferenceError,
    InferenceTimeoutError,
    ModelNotFoundError,
    OllamaNotInstalledError,
    OllamaNotRunningError,
)
from app.ai.learning_models import ExplanationResult, MCQ, MCQSet, SummaryResult
from app.ai.learning_service import LearningFeatureService
from app.ai.llm_client import LLMClient
from app.ai.ollama_manager import OllamaManager, OllamaModelInfo
from app.ai.prompt_builder import DEFAULT_SYSTEM_PROMPT, PromptBuilder

__all__ = [
    "AIError",
    "OllamaNotInstalledError",
    "OllamaNotRunningError",
    "ModelNotFoundError",
    "InferenceTimeoutError",
    "InferenceError",
    "GenerationCancelledError",
    "OllamaModelInfo",
    "OllamaManager",
    "LLMClient",
    "PromptBuilder",
    "DEFAULT_SYSTEM_PROMPT",
    "ExplanationResult",
    "LearningFeatureService",
    "MCQ",
    "MCQSet",
    "SummaryResult",
]
