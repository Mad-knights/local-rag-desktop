"""Unit and integration test suite for Phase 13 — Application Stabilization & UI/UX Bug Resolution."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.ai.ai_errors import GenerationCancelledError, InferenceError
from app.ai.llm_client import LLMClient
from app.core.config import AppConfig
from app.database.book_repository import BookRepository
from app.database.conversation_repository import ConversationRepository
from app.database.models import BookRecord
from app.gui.chat_message import ChatMessageWidget
from app.gui.chat_widget import ChatWidget
from app.gui.main_window import MainWindow
from app.workers.chat_worker import ChatWorker
import unittest


class TestPhase13Stabilization(unittest.TestCase):
    """Test suite covering Ollama streaming, empty response safeguards, worker threading, and layout repair."""

    @classmethod
    def setUpClass(cls) -> None:
        if not QApplication.instance():
            cls.app = QApplication([])
        else:
            cls.app = QApplication.instance()

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.config = AppConfig(project_root=Path(self.temp_dir))
        self.client = LLMClient(api_url="http://127.0.0.1:11434")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_llm_client_stream_chat_with_thinking_handling(self) -> None:
        """Verify LLMClient stream_chat parses JSON chunks and buffers correctly with think=False payload."""
        lines = [
            b'{"model":"qwen3.5:4b","message":{"role":"assistant","content":"Hello"},"done":false}\n',
            b'{"model":"qwen3.5:4b","message":{"role":"assistant","content":" world"},"done":false}\n',
            b'{"model":"qwen3.5:4b","message":{"role":"assistant","content":"!"},"done":true}\n',
        ]

        mock_resp = MagicMock()
        mock_resp.__iter__.return_value = iter(lines)
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
            tokens = list(self.client.stream_chat([{"role": "user", "content": "Hi"}]))
            self.assertEqual("".join(tokens), "Hello world!")

            # Verify that request payload contained think=False
            req_arg = mock_urlopen.call_args[0][0]
            payload = json.loads(req_arg.data.decode("utf-8"))
            self.assertIn("think", payload)
            self.assertFalse(payload["think"])
            self.assertTrue(payload["stream"])

    def test_llm_client_generate_chat_uses_stream_false(self) -> None:
        """Verify LLMClient generate_chat makes direct request with stream=False."""
        mock_resp_json = {
            "model": "qwen3.5:4b",
            "message": {"role": "assistant", "content": "Direct complete answer."},
            "done": True,
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(mock_resp_json).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
            result = self.client.generate_chat([{"role": "user", "content": "Hello"}])
            self.assertEqual(result, "Direct complete answer.")

            req_arg = mock_urlopen.call_args[0][0]
            payload = json.loads(req_arg.data.decode("utf-8"))
            self.assertFalse(payload["stream"])
            self.assertFalse(payload["think"])

    def test_chat_worker_detects_empty_response_and_emits_failure(self) -> None:
        """Verify ChatWorker does not emit generation_finished with empty string and prevents blank messages."""
        mock_rag = MagicMock()
        # Mock generator returning empty tokens
        def empty_generator():
            yield ""
            yield "  "

        mock_rag.stream_answer.return_value = (empty_generator(), [])
        worker = ChatWorker(
            rag_pipeline=mock_rag,
            question="What is this book about?",
            conversation_id=1,
        )

        finished_mock = MagicMock()
        failed_mock = MagicMock()
        worker.generation_finished.connect(finished_mock)
        worker.generation_failed.connect(failed_mock)

        worker.run()

        # generation_finished must NOT be emitted
        finished_mock.assert_not_called()
        # generation_failed MUST be emitted
        failed_mock.assert_called_once()
        self.assertIn("empty response", failed_mock.call_args[0][0].lower())

    def test_chat_worker_cancellation_preserves_state(self) -> None:
        """Verify requesting cancellation emits generation_cancelled and halts safely."""
        mock_rag = MagicMock()
        def infinite_generator():
            yield "Token 1"
            yield "Token 2"
            yield "Token 3"

        mock_rag.stream_answer.return_value = (infinite_generator(), [])
        worker = ChatWorker(
            rag_pipeline=mock_rag,
            question="Tell me a story",
            conversation_id=1,
        )

        cancelled_mock = MagicMock()
        worker.generation_cancelled.connect(cancelled_mock)

        # Cancel immediately before or during first token
        worker.request_cancel()
        worker.run()

        cancelled_mock.assert_called_once()

    def test_chat_message_widget_adjusts_height_properly(self) -> None:
        """Verify ChatMessageWidget recalculates and sets reasonable height without clipping text."""
        msg_widget = ChatMessageWidget(role="assistant", content="Initial short message.")
        initial_height = msg_widget.content_display.height()
        self.assertGreaterEqual(initial_height, 32)

        long_content = "This is a detailed paragraph.\n" * 10
        msg_widget.update_text(long_content)
        new_height = msg_widget.content_display.height()
        self.assertGreater(new_height, initial_height)

    def test_main_window_composer_and_settings_controls_enabled(self) -> None:
        """Verify MainWindow composer input, ask button, and sidebar settings button are enabled and functional."""
        window = MainWindow(self.config)
        window.show()
        try:
            self.assertTrue(window.settings_button.isEnabled())
            self.assertTrue(window.composer_input.isEnabled())
            self.assertTrue(window.send_button.isEnabled())

            # Test view switching hides composer bar in chat view and shows in doc view
            window._switch_to_chat_view()
            self.assertFalse(window.composer_frame.isVisible())
            self.assertEqual(window.workspace_stack.currentWidget(), window.chat_widget)

            window._switch_to_doc_view()
            self.assertTrue(window.composer_frame.isVisible())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
