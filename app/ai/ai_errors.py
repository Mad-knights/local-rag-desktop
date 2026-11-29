"""Custom exception hierarchy for AI and local LLM runtime operations."""

from __future__ import annotations


class AIError(Exception):
    """Base exception for all AI, LLM, and prompt generation errors."""


class OllamaNotInstalledError(AIError):
    """Raised when the Ollama executable or installation directory cannot be located."""


class OllamaNotRunningError(AIError):
    """Raised when the Ollama background daemon or local HTTP API is not responding."""


class ModelNotFoundError(AIError):
    """Raised when a requested model is not downloaded or available locally in Ollama."""


class InferenceTimeoutError(AIError):
    """Raised when LLM response generation exceeds the allowed timeout."""


class InferenceError(AIError):
    """Raised when LLM response generation fails or produces malformed output."""


class GenerationCancelledError(AIError):
    """Raised when generation is aborted early by user request."""
