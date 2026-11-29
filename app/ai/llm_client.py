"""Local Ollama LLM client supporting token-by-token streaming and cancellation."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Generator
from typing import Any

from app.ai.ai_errors import (
    GenerationCancelledError,
    InferenceError,
    InferenceTimeoutError,
    ModelNotFoundError,
    OllamaNotRunningError,
)


class LLMClient:
    """Client for local Ollama chat completions API with streaming support."""

    def __init__(
        self,
        api_url: str = "http://localhost:11434",
        default_model: str = "qwen3.5:4b",
        default_temperature: float = 0.2,
        default_context_window: int = 3072,
        default_max_tokens: int = 512,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.default_model = default_model
        self.default_temperature = default_temperature
        self.default_context_window = default_context_window
        self.default_max_tokens = default_max_tokens

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        context_window: int | None = None,
        max_tokens: int | None = None,
        format: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_sec: float = 60.0,
        enable_thinking: bool = False,
    ) -> Generator[str, None, None]:
        """Stream response tokens from Ollama `/api/chat`.

        Yields each token string as it is streamed from the model.
        Supports buffering of partial line chunks and handles models with thinking modes.
        Raises `GenerationCancelledError` if `cancel_check` returns True.
        """
        target_model = model or self.default_model
        temp = temperature if temperature is not None else self.default_temperature
        ctx = context_window if context_window is not None else self.default_context_window
        num_predict = max_tokens if max_tokens is not None else self.default_max_tokens

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temp,
                "num_ctx": ctx,
                "num_predict": num_predict,
            },
        }
        # Explicitly control reasoning/thinking mode for models supporting it (e.g. qwen3.5, deepseek)
        payload["think"] = enable_thinking

        if format is not None:
            payload["format"] = format

        req = urllib.request.Request(
            f"{self.api_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                # Iterate line by line over the HTTP response stream or line-iterable object
                for raw_line in response:
                    if cancel_check and cancel_check():
                        raise GenerationCancelledError("Inference cancelled by user.")

                    line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else str(raw_line).strip()
                    if not line:
                        continue

                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # Error handling inside chunk
                    if "error" in chunk:
                        err_msg = chunk["error"]
                        if "not found" in err_msg.lower():
                            raise ModelNotFoundError(f"Model '{target_model}' not found in Ollama: {err_msg}")
                        raise InferenceError(f"Ollama inference error: {err_msg}")

                    msg = chunk.get("message", {})
                    token = msg.get("content", "")
                    if token:
                        yield token

                    if chunk.get("done", False):
                        return

        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise ModelNotFoundError(f"Model '{target_model}' not found in Ollama.") from exc
            raise InferenceError(f"Ollama HTTP error {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise OllamaNotRunningError(f"Cannot reach Ollama server at {self.api_url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise InferenceTimeoutError(f"Generation timed out after {timeout_sec}s.") from exc
        except (GenerationCancelledError, ModelNotFoundError, InferenceError, OllamaNotRunningError):
            raise
        except Exception as exc:
            raise InferenceError(f"Unexpected generation failure: {exc}") from exc

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        context_window: int | None = None,
        max_tokens: int | None = None,
        format: str | None = None,
        timeout_sec: float = 60.0,
        enable_thinking: bool = False,
    ) -> str:
        """Generate a complete non-streaming response directly via Ollama `/api/chat` with stream=False."""
        target_model = model or self.default_model
        temp = temperature if temperature is not None else self.default_temperature
        ctx = context_window if context_window is not None else self.default_context_window
        num_predict = max_tokens if max_tokens is not None else self.default_max_tokens

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_ctx": ctx,
                "num_predict": num_predict,
            },
        }
        payload["think"] = enable_thinking
        if format is not None:
            payload["format"] = format

        req = urllib.request.Request(
            f"{self.api_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                raw_data = response.read().decode("utf-8", errors="replace")
                data = json.loads(raw_data)

                if "error" in data:
                    err_msg = data["error"]
                    if "not found" in err_msg.lower():
                        raise ModelNotFoundError(f"Model '{target_model}' not found in Ollama: {err_msg}")
                    raise InferenceError(f"Ollama inference error: {err_msg}")

                msg = data.get("message", {})
                content = msg.get("content", "")
                return content
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise ModelNotFoundError(f"Model '{target_model}' not found in Ollama.") from exc
            raise InferenceError(f"Ollama HTTP error {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise OllamaNotRunningError(f"Cannot reach Ollama server at {self.api_url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise InferenceTimeoutError(f"Generation timed out after {timeout_sec}s.") from exc
        except (ModelNotFoundError, InferenceError, OllamaNotRunningError):
            raise
        except Exception as exc:
            raise InferenceError(f"Unexpected generation failure: {exc}") from exc
