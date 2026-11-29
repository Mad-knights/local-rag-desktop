"""Ollama process, environment detection, and local model management."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.ai.ai_errors import (
    ModelNotFoundError,
    OllamaNotInstalledError,
    OllamaNotRunningError,
)

OLLAMA_DOWNLOAD_URL = "https://ollama.com/download/windows"


@dataclass(slots=True)
class OllamaModelInfo:
    """Metadata representing an installed local Ollama model."""

    name: str
    size_bytes: int
    modified_at: str
    digest: str
    parameter_size: str = ""
    quantization_level: str = ""

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024**3)

    def human_size(self) -> str:
        if self.size_bytes < 1024**3:
            return f"{self.size_bytes / (1024**2):.1f} MB"
        return f"{self.size_gb:.2f} GB"


class OllamaManager:
    """Manages Ollama installation detection, server lifecycle, and model catalog."""

    def __init__(
        self,
        api_url: str = "http://localhost:11434",
        install_dir: Path | None = None,
        models_dir: Path = Path(r"D:\OllamaModels"),
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.install_dir = install_dir or Path(r"C:\Users\ASUS\AppData\Local\Programs\Ollama")
        self.models_dir = models_dir
        self._server_process: subprocess.Popen | None = None

        # Ensure model storage directory exists
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def get_executable_path(self) -> Path | None:
        """Find the ollama.exe binary in install_dir or on system PATH."""
        # Check explicit install directory
        direct_path = self.install_dir / "ollama.exe"
        if direct_path.is_file():
            return direct_path

        # Check system PATH
        which_path = shutil.which("ollama")
        if which_path:
            return Path(which_path)

        return None

    def is_installed(self) -> bool:
        """Return True if the Ollama executable can be located."""
        return self.get_executable_path() is not None

    def is_server_running(self, timeout_sec: float = 2.0) -> bool:
        """Check whether the Ollama local HTTP API is reachable and responding."""
        try:
            req = urllib.request.Request(f"{self.api_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as response:
                return response.status == 200
        except Exception:
            return False

    def get_process_env(self) -> dict[str, str]:
        """Return environment variables ensuring OLLAMA_MODELS points to configured storage."""
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = str(self.models_dir)
        return env

    def start_server(self) -> bool:
        """Launch the Ollama server background daemon if it is not already running."""
        if self.is_server_running():
            return True

        exe = self.get_executable_path()
        if not exe:
            raise OllamaNotInstalledError(
                f"Ollama executable not found. Please install Ollama from {OLLAMA_DOWNLOAD_URL}."
            )

        env = self.get_process_env()
        try:
            # Launch detached process on Windows so GUI is not blocked
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS

            self._server_process = subprocess.Popen(
                [str(exe), "serve"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            # Give server up to 4 seconds to become healthy
            import time
            for _ in range(8):
                time.sleep(0.5)
                if self.is_server_running(timeout_sec=1.0):
                    return True
            return self.is_server_running()
        except Exception as exc:
            raise OllamaNotRunningError(f"Failed to start Ollama server: {exc}") from exc

    def list_installed_models(self) -> list[OllamaModelInfo]:
        """Fetch all downloaded models from the local Ollama API."""
        if not self.is_server_running():
            raise OllamaNotRunningError("Ollama server is not running or not reachable.")

        try:
            req = urllib.request.Request(f"{self.api_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as response:
                data = json.loads(response.read().decode("utf-8"))

            models: list[OllamaModelInfo] = []
            for item in data.get("models", []):
                details = item.get("details", {})
                models.append(
                    OllamaModelInfo(
                        name=item.get("name", ""),
                        size_bytes=int(item.get("size", 0)),
                        modified_at=item.get("modified_at", ""),
                        digest=item.get("digest", ""),
                        parameter_size=details.get("parameter_size", ""),
                        quantization_level=details.get("quantization_level", ""),
                    )
                )
            return models
        except urllib.error.URLError as exc:
            raise OllamaNotRunningError(f"Failed to connect to Ollama API: {exc}") from exc
        except Exception as exc:
            raise OllamaNotRunningError(f"Error parsing Ollama models: {exc}") from exc

    def is_model_available(self, model_name: str) -> bool:
        """Check if a specific model (e.g. 'qwen3.5:4b') is installed."""
        models = self.list_installed_models()
        target = model_name.strip().lower()
        for m in models:
            m_name = m.name.lower()
            if m_name == target or m_name.startswith(f"{target}:") or target.startswith(f"{m_name}:"):
                return True
        return False

    def pull_model(
        self,
        model_name: str,
        progress_callback: Callable[[str, int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Stream model pull from Ollama library into OLLAMA_MODELS."""
        if not self.is_server_running():
            raise OllamaNotRunningError("Ollama server is not running.")

        payload = json.dumps({"name": model_name, "stream": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_url}/api/pull",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=300.0) as response:
                for line in response:
                    if cancel_check and cancel_check():
                        return False
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line.decode("utf-8"))
                        status = chunk.get("status", "")
                        completed = chunk.get("completed", 0)
                        total = chunk.get("total", 0)
                        if progress_callback:
                            progress_callback(status, completed, total)
                    except json.JSONDecodeError:
                        continue
            return True
        except Exception as exc:
            raise OllamaNotRunningError(f"Failed to pull model '{model_name}': {exc}") from exc
