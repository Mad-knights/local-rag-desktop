"""Unit and integration test suite for Phase 11 — Additional AI Learning Features.

Tests Summaries, Explanations, Multiple Choice Questions (MCQs), prompt builders,
deterministic validation, duplicate detection, grounding, and PySide6 dialogs.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import fitz  # PyMuPDF
from PySide6.QtWidgets import QApplication

from app.ai.learning_models import (
    MCQ,
    ExplanationResult,
    MCQSet,
    SummaryResult,
)
from app.ai.learning_service import LearningFeatureService, _is_near_duplicate
from app.ai.prompt_builder import (
    build_explanation_prompt,
    build_mcq_prompt,
    build_summary_prompt,
)
from app.gui.explanation_dialog import ExplanationDialog
from app.gui.mcq_dialog import MCQDialog
from app.gui.summary_dialog import SummaryDialog
from app.rag.source_reference import SourceReference
from app.vectorstore.vector_config import SearchResult

_qapp = QApplication.instance() or QApplication([])


def create_sample_pdf(path: Path, num_pages: int = 3) -> Path:
    """Create a sample PDF file for testing."""
    doc = fitz.open()
    for i in range(1, num_pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 100), f"Sample Book - Page {i}\nContent for page {i}")
    doc.save(str(path))
    doc.close()
    return path


class TestLearningModels(unittest.TestCase):
    """Test dataclasses for SummaryResult, ExplanationResult, MCQ, and MCQSet."""

    def test_summary_result_serialization(self) -> None:
        src = SourceReference(
            book_id=1,
            book_title="Test Book",
            pdf_path="/path/test.pdf",
            page_start=5,
            page_end=5,
            chunk_id=10,
            chunk_text="A neural network consists of layers.",
            relevance_score=0.88,
            source_tag="S1",
        )
        res = SummaryResult(
            topic="Neural Networks",
            summary_type="topic",
            length="medium",
            bullet_points=["Point 1", "Point 2"],
            raw_text="- Point 1\n- Point 2",
            sources=[src],
            is_grounded=True,
        )
        d = res.to_dict()
        self.assertEqual(d["topic"], "Neural Networks")
        self.assertEqual(d["summary_type"], "topic")
        self.assertEqual(d["length"], "medium")
        self.assertEqual(len(d["bullet_points"]), 2)
        self.assertEqual(len(d["sources"]), 1)
        self.assertTrue(d["is_grounded"])

        # Deserialize back
        restored = SummaryResult.from_dict(d)
        self.assertEqual(restored.topic, "Neural Networks")
        self.assertEqual(len(restored.bullet_points), 2)
        self.assertEqual(restored.sources[0].book_title, "Test Book")

    def test_explanation_result_serialization(self) -> None:
        res = ExplanationResult(
            topic="Backpropagation",
            style="step-by-step",
            overview="Backpropagation computes gradients.",
            steps=["Forward pass", "Compute loss", "Backward pass"],
            key_takeaway="It uses the chain rule.",
            raw_text="Overview...",
            sources=[],
            is_grounded=True,
        )
        d = res.to_dict()
        self.assertEqual(d["topic"], "Backpropagation")
        self.assertEqual(d["style"], "step-by-step")
        self.assertEqual(len(d["steps"]), 3)
        self.assertEqual(d["key_takeaway"], "It uses the chain rule.")

        restored = ExplanationResult.from_dict(d)
        self.assertEqual(restored.topic, "Backpropagation")
        self.assertEqual(restored.steps[1], "Compute loss")

    def test_mcq_answer_and_serialization(self) -> None:
        mcq = MCQ(
            id=1,
            question="What is backpropagation?",
            options={
                "A": "Forward activation",
                "B": "Gradient calculation algorithm",
                "C": "Data augmentation technique",
                "D": "Hardware accelerator",
            },
            correct_option="B",
            explanation="Backpropagation calculates gradients using the chain rule.",
            difficulty="Medium",
        )
        self.assertFalse(mcq.is_correct)
        self.assertIsNone(mcq.user_selected_option)

        # Answer incorrectly
        mcq.answer("A")
        self.assertFalse(mcq.is_correct)
        self.assertEqual(mcq.user_selected_option, "A")

        # Answer correctly
        mcq.answer("B")
        self.assertTrue(mcq.is_correct)
        self.assertEqual(mcq.user_selected_option, "B")

        d = mcq.to_dict()
        self.assertEqual(d["correct_option"], "B")
        self.assertEqual(d["user_selected_option"], "B")
        self.assertTrue(d["is_correct"])

        restored = MCQ.from_dict(d)
        self.assertEqual(restored.question, "What is backpropagation?")
        self.assertTrue(restored.is_correct)

    def test_mcq_set_scoring(self) -> None:
        q1 = MCQ(
            id=1,
            question="Q1",
            options={"A": "a", "B": "b", "C": "c", "D": "d"},
            correct_option="A",
            explanation="Exp 1",
            difficulty="Easy",
        )
        q2 = MCQ(
            id=2,
            question="Q2",
            options={"A": "a", "B": "b", "C": "c", "D": "d"},
            correct_option="C",
            explanation="Exp 2",
            difficulty="Easy",
        )
        mcq_set = MCQSet(topic="Test Topic", difficulty="Easy", questions=[q1, q2])

        self.assertEqual(mcq_set.total_questions, 2)
        self.assertEqual(mcq_set.score, 0)
        self.assertEqual(mcq_set.accuracy_percent, 0.0)

        # Answer 1 correctly and 1 incorrectly
        q1.answer("A")
        q2.answer("B")
        self.assertEqual(mcq_set.score, 1)
        self.assertEqual(mcq_set.accuracy_percent, 50.0)

        # Answer both correctly
        q2.answer("C")
        self.assertEqual(mcq_set.score, 2)
        self.assertEqual(mcq_set.accuracy_percent, 100.0)


class TestPromptBuilders(unittest.TestCase):
    """Test prompt building templates and formatting."""

    def test_build_summary_prompt_lengths(self) -> None:
        for length, expected_range in [
            ("short", "3-5"),
            ("medium", "5-8"),
            ("detailed", "8-15"),
        ]:
            prompt = build_summary_prompt("Transformer Architecture", "Relevant context text", length=length)
            self.assertIn("Transformer Architecture", prompt)
            self.assertIn("Relevant context text", prompt)
            self.assertIn(expected_range, prompt)
            self.assertIn('"bullet_points"', prompt)

    def test_build_explanation_prompt_styles(self) -> None:
        styles = ["simple", "detailed", "step-by-step", "example-based", "exam-oriented"]
        for s in styles:
            prompt = build_explanation_prompt("Gradient Descent", "Context text", style=s)
            self.assertIn("Gradient Descent", prompt)
            self.assertIn('"overview"', prompt)
            self.assertIn('"steps"', prompt)
            self.assertIn('"key_takeaway"', prompt)

    def test_build_mcq_prompt_options_and_schema(self) -> None:
        prompt = build_mcq_prompt("Sorting Algorithms", "Context text", count=5, difficulty="Medium")
        self.assertIn("Sorting Algorithms", prompt)
        self.assertIn("5", prompt)
        self.assertIn("Medium", prompt)
        self.assertIn('"options"', prompt)
        self.assertIn('"A"', prompt)
        self.assertIn('"B"', prompt)
        self.assertIn('"C"', prompt)
        self.assertIn('"D"', prompt)
        self.assertIn('"correct_option"', prompt)
        self.assertIn('"explanation"', prompt)


class TestLearningFeatureService(unittest.TestCase):
    """Comprehensive test suite for LearningFeatureService operations."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.sample_pdf = create_sample_pdf(self.tmp / "sample.pdf")

        # Mock hybrid retriever
        self.mock_retriever = MagicMock()
        self.sample_chunk = SearchResult(
            chunk_id=101,
            book_id=1,
            book_title="Computer Vision with PyTorch",
            original_chunk_text="A convolutional layer applies convolution filters to input feature maps.",
            start_page=3,
            end_page=3,
            chunk_index=0,
            similarity_score=0.89,
            model_name="test-model",
            pdf_path=str(self.sample_pdf),
        )
        self.mock_retriever.retrieve.return_value = [self.sample_chunk]

        # Mock LLM client
        self.mock_llm_client = MagicMock()

        # Mock ContextBuilder
        self.mock_context_builder = MagicMock()
        self.mock_context_builder.build_context.return_value = (
            "[1] Computer Vision with PyTorch, Page 3: A convolutional layer applies filters.",
            [{"source_tag": "S1", "book_id": 1, "page_start": 3, "page_end": 3}],
        )

        # Mock book repo
        self.mock_book_repo = MagicMock()
        mock_book = MagicMock()
        mock_book.title = "Computer Vision with PyTorch"
        mock_book.file_path = self.sample_pdf
        self.mock_book_repo.find_by_id.return_value = mock_book

        # Service under test
        self.service = LearningFeatureService(
            hybrid_retriever=self.mock_retriever,
            llm_client=self.mock_llm_client,
            context_builder=self.mock_context_builder,
            reranker=None,
            context_manager=None,
            book_repo=self.mock_book_repo,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_summary_generation(self) -> None:
        llm_response = json.dumps(
            {
                "topic": "Convolutional Layers",
                "summary": [
                    "Applies convolution filters to feature maps.",
                    "Extracts spatial features from image data.",
                    "Uses parameter sharing to reduce weights.",
                ],
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_summary("Convolutional Layers", book_ids=[1], length="short")

        self.assertIsInstance(res, SummaryResult)
        self.assertEqual(res.topic, "Convolutional Layers")
        self.assertEqual(len(res.bullet_points), 3)
        self.assertTrue(res.is_grounded)
        self.assertEqual(len(res.sources), 1)

    def test_summary_structured_output(self) -> None:
        llm_response = json.dumps(
            {
                "topic": "CNNs",
                "summary": ["Point A", "Point B", "Point C", "Point D", "Point E"],
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_summary("CNNs", summary_type="topic", length="medium")
        self.assertEqual(res.summary_type, "topic")
        self.assertEqual(res.length, "medium")
        self.assertEqual(len(res.bullet_points), 5)
        self.assertTrue(res.raw_text.startswith("- Point A"))

    def test_summary_source_references(self) -> None:
        llm_response = json.dumps({"topic": "CNNs", "summary": ["Point 1"]})
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_summary("CNNs")
        self.assertTrue(len(res.sources) > 0)
        src = res.sources[0]
        self.assertEqual(src.book_title, "Computer Vision with PyTorch")
        self.assertEqual(src.display_page_number, 3)
        self.assertIn("convolutional", src.chunk_text.lower())

    def test_summary_rejects_ungrounded_content(self) -> None:
        # Simulate no retrieved passages
        self.mock_retriever.retrieve.return_value = []

        res = self.service.generate_summary("Quantum Computing in Biology")
        self.assertFalse(res.is_grounded)
        self.assertEqual(len(res.sources), 0)
        self.assertIn("No relevant content found", res.bullet_points[0])

    def test_explanation_generation(self) -> None:
        llm_response = json.dumps(
            {
                "topic": "Feature Maps",
                "overview": "Feature maps represent activations across filters.",
                "steps": [
                    "Filter slides over input image.",
                    "Dot products are computed.",
                    "Non-linear activation function is applied.",
                ],
                "key_takeaway": "Feature maps preserve spatial relationships while abstracting features.",
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_explanation("Feature Maps", style="step-by-step")
        self.assertIsInstance(res, ExplanationResult)
        self.assertEqual(res.topic, "Feature Maps")
        self.assertEqual(res.style, "step-by-step")
        self.assertEqual(len(res.steps), 3)
        self.assertEqual(
            res.key_takeaway,
            "Feature maps preserve spatial relationships while abstracting features.",
        )
        self.assertTrue(res.is_grounded)

    def test_explanation_styles(self) -> None:
        for style in ["simple", "detailed", "step-by-step", "example-based", "exam-oriented"]:
            llm_response = json.dumps(
                {
                    "topic": "Kernels",
                    "overview": f"{style} overview",
                    "steps": ["Step 1"],
                    "key_takeaway": "Takeaway",
                }
            )
            self.mock_llm_client.generate_chat.return_value = llm_response

            res = self.service.generate_explanation("Kernels", style=style)
            self.assertEqual(res.style, style)

    def test_explanation_source_references(self) -> None:
        llm_response = json.dumps(
            {
                "topic": "Filters",
                "overview": "Overview text",
                "steps": ["Step 1"],
                "key_takeaway": "Takeaway",
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_explanation("Filters")
        self.assertEqual(len(res.sources), 1)
        self.assertEqual(res.sources[0].book_title, "Computer Vision with PyTorch")

    def test_explanation_topic_shift(self) -> None:
        # Mock a conversation context manager with prior conversation about 'History of Rome'
        mock_cm = MagicMock()
        mock_ctx = MagicMock()
        mock_ctx.rolling_summary = "User previously discussed the Roman Empire."
        mock_ctx.recent_turn_pairs = []
        mock_cm.get_conversation_context.return_value = mock_ctx
        mock_res = MagicMock()
        mock_res.effective_query = "Neural Networks"
        mock_cm.resolve_query.return_value = mock_res

        self.service.context_manager = mock_cm

        llm_response = json.dumps(
            {
                "topic": "Neural Networks",
                "overview": "Overview of neural networks",
                "steps": ["Input", "Output"],
                "key_takeaway": "Networks learn representations.",
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_explanation("Neural Networks", conversation_id=42)
        self.assertEqual(res.topic, "Neural Networks")
        self.mock_retriever.retrieve.assert_called()
        retrieval_query = self.mock_retriever.retrieve.call_args[1]["query"]
        self.assertIn("Neural Networks", retrieval_query)

    def test_mcq_generation(self) -> None:
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "What is the primary role of a convolutional filter?",
                        "options": {
                            "A": "Extract spatial feature patterns",
                            "B": "Sort pixel intensities",
                            "C": "Compress PDF documents",
                            "D": "Perform database joins",
                        },
                        "correct_option": "A",
                        "explanation": "Filters convolve with images to extract spatial patterns.",
                        "difficulty": "Medium",
                    }
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Convolutional Filters", count=5, difficulty="Medium")
        self.assertIsInstance(res, MCQSet)
        self.assertEqual(len(res.questions), 1)
        q = res.questions[0]
        self.assertEqual(q.correct_option, "A")
        self.assertEqual(len(q.options), 4)

    def test_mcq_has_four_options(self) -> None:
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "Which of these is an activation function?",
                        "options": {"A": "ReLU", "B": "SGD", "C": "Adam", "D": "RMSProp"},
                        "correct_option": "A",
                        "explanation": "ReLU is a non-linear activation function.",
                        "difficulty": "Easy",
                    }
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Activations")
        q = res.questions[0]
        self.assertEqual(set(q.options.keys()), {"A", "B", "C", "D"})

    def test_mcq_correct_option_is_valid(self) -> None:
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "Valid Question?",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "c",  # Lowercase should be normalized to 'C'
                        "explanation": "Explanation",
                        "difficulty": "Easy",
                    }
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Test")
        self.assertEqual(res.questions[0].correct_option, "C")

    def test_mcq_has_explanation(self) -> None:
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "Valid Question?",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "A",
                        "explanation": "Grounded explanation text based on the book.",
                        "difficulty": "Easy",
                    }
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Test")
        self.assertTrue(len(res.questions[0].explanation) > 0)

    def test_mcq_source_references(self) -> None:
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "Question with source?",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "A",
                        "explanation": "Exp",
                        "difficulty": "Easy",
                    }
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Test")
        q = res.questions[0]
        self.assertIsNotNone(q.source_reference)
        self.assertEqual(q.source_reference.book_title, "Computer Vision with PyTorch")

    def test_mcq_invalid_output_rejected(self) -> None:
        # Invalid questions: missing options, wrong option keys, invalid correct_option
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "Invalid 1: only 2 options",
                        "options": {"A": "1", "B": "2"},
                        "correct_option": "A",
                        "explanation": "Exp",
                    },
                    {
                        "question": "Invalid 2: correct option not in options",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "E",
                        "explanation": "Exp",
                    },
                    {
                        "question": "Valid Question",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "B",
                        "explanation": "Exp",
                    },
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Test")
        # Only the valid question should survive
        self.assertEqual(len(res.questions), 1)
        self.assertEqual(res.questions[0].question, "Valid Question")

    def test_mcq_duplicate_detection(self) -> None:
        self.assertTrue(
            _is_near_duplicate(
                "What is the function of a convolutional layer?",
                "What is the primary function of a convolutional layer in CNNs?",
                threshold=0.70,
            )
        )
        self.assertFalse(
            _is_near_duplicate(
                "What is the function of a convolutional layer?",
                "How does backpropagation compute gradients?",
                threshold=0.70,
            )
        )

        # Service deduplication
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": "What is backpropagation in deep learning?",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "A",
                        "explanation": "Exp",
                    },
                    {
                        "question": "What is backpropagation in deep neural networks?",  # Near duplicate
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "B",
                        "explanation": "Exp",
                    },
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Backprop")
        self.assertEqual(len(res.questions), 1)

    def test_mcq_difficulty_modes(self) -> None:
        for diff in ["Easy", "Medium", "Hard"]:
            llm_response = json.dumps(
                {
                    "questions": [
                        {
                            "question": f"Question {diff}",
                            "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                            "correct_option": "A",
                            "explanation": "Exp",
                            "difficulty": diff,
                        }
                    ]
                }
            )
            self.mock_llm_client.generate_chat.return_value = llm_response

            res = self.service.generate_mcqs("Topic", difficulty=diff)
            self.assertEqual(res.difficulty, diff)
            self.assertEqual(res.questions[0].difficulty, diff)

    def test_mcq_quantity_limits(self) -> None:
        # Request count=2, but LLM returns 3 questions
        llm_response = json.dumps(
            {
                "questions": [
                    {
                        "question": f"Q{i}",
                        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                        "correct_option": "A",
                        "explanation": "Exp",
                    }
                    for i in range(1, 4)
                ]
            }
        )
        self.mock_llm_client.generate_chat.return_value = llm_response

        res = self.service.generate_mcqs("Topic", count=2)
        self.assertEqual(len(res.questions), 2)

    def test_learning_features_use_verified_retrieval(self) -> None:
        self.mock_retriever.retrieve.reset_mock()
        self.mock_llm_client.generate_chat.return_value = json.dumps(
            {"topic": "T", "summary": ["Point"]}
        )

        self.service.generate_summary("Convolution")
        self.mock_retriever.retrieve.assert_called_once()

    def test_learning_features_do_not_use_memory_as_evidence(self) -> None:
        mock_cm = MagicMock()
        mock_ctx = MagicMock()
        mock_ctx.rolling_summary = "Factual memory claims that apples are purple."
        mock_ctx.recent_turn_pairs = []
        mock_cm.get_conversation_context.return_value = mock_ctx
        self.service.context_manager = mock_cm

        self.mock_llm_client.generate_chat.return_value = json.dumps(
            {"topic": "Apples", "summary": ["Point"]}
        )

        self.service.generate_summary("Apples", conversation_id=10)

        # Inspect prompt/messages passed to LLM
        call_kwargs = self.mock_llm_client.generate_chat.call_args[1]
        prompt_arg = str(call_kwargs.get("messages") or call_kwargs.get("prompt", ""))
        # The prompt must contain the book context, not the memory claim as factual evidence
        self.assertNotIn("apples are purple", prompt_arg.lower())

    def test_learning_sources_are_current_turn_sources(self) -> None:
        self.mock_llm_client.generate_chat.return_value = json.dumps(
            {"topic": "CNN", "summary": ["Point"]}
        )
        res = self.service.generate_summary("CNN")
        self.assertEqual(len(res.sources), 1)
        self.assertEqual(res.sources[0].chunk_id, 101)


class TestLearningDialogs(unittest.TestCase):
    """Test PySide6 dialogs for SummaryDialog, ExplanationDialog, and MCQDialog."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.sample_pdf = create_sample_pdf(self.tmp / "sample.pdf")

        self.mock_service = MagicMock(spec=LearningFeatureService)
        self.sample_source = SourceReference(
            book_id=1,
            book_title="Sample Book",
            pdf_path=str(self.sample_pdf),
            page_start=1,
            page_end=1,
            chunk_id=1,
            chunk_text="Sample text on page 1",
            relevance_score=0.95,
            source_tag="S1",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_summary_dialog(self) -> None:
        dlg = SummaryDialog(
            learning_service=self.mock_service,
            default_topic="Machine Learning",
            book_ids=[1],
        )
        self.assertEqual(dlg.topic_input.text(), "Machine Learning")
        self.assertIsNotNone(dlg.generate_btn)
        self.assertIsNotNone(dlg.length_combo)

        # Simulate finished summary
        result = SummaryResult(
            topic="Machine Learning",
            summary_type="topic",
            length="medium",
            bullet_points=["Point 1", "Point 2"],
            raw_text="- Point 1\n- Point 2",
            sources=[self.sample_source],
            is_grounded=True,
        )
        dlg._on_summary_finished(result)
        self.assertEqual(dlg._current_result, result)
        dlg.close()

    def test_explanation_dialog(self) -> None:
        dlg = ExplanationDialog(
            learning_service=self.mock_service,
            default_topic="Gradient Descent",
            book_ids=[1],
        )
        self.assertEqual(dlg.topic_input.text(), "Gradient Descent")
        self.assertIsNotNone(dlg.generate_btn)
        self.assertIsNotNone(dlg.style_combo)

        # Simulate finished explanation
        result = ExplanationResult(
            topic="Gradient Descent",
            style="step-by-step",
            overview="Overview text",
            steps=["Step 1", "Step 2"],
            key_takeaway="Takeaway note",
            raw_text="",
            sources=[self.sample_source],
            is_grounded=True,
        )
        dlg._on_explanation_finished(result)
        self.assertEqual(dlg._current_result, result)
        dlg.close()

    def test_mcq_dialog(self) -> None:
        dlg = MCQDialog(
            learning_service=self.mock_service,
            default_topic="Neural Networks",
            book_ids=[1],
        )
        self.assertEqual(dlg.topic_input.text(), "Neural Networks")
        self.assertEqual(dlg.stack.currentIndex(), 0)

        # Setup finished mcqs
        q = MCQ(
            id=1,
            question="What is an epoch?",
            options={
                "A": "One complete pass through dataset",
                "B": "A single gradient update",
                "C": "Learning rate parameter",
                "D": "Batch size",
            },
            correct_option="A",
            explanation="An epoch is one full pass through the training data.",
            difficulty="Easy",
            source_reference=self.sample_source,
        )
        mcq_set = MCQSet(topic="Neural Networks", difficulty="Easy", questions=[q])

        dlg._on_mcqs_finished(mcq_set)
        self.assertEqual(dlg.stack.currentIndex(), 1)
        self.assertEqual(dlg.question_text_lbl.text(), "What is an epoch?")
        dlg.close()

    def test_mcq_answer_flow(self) -> None:
        dlg = MCQDialog(
            learning_service=self.mock_service,
            default_topic="Neural Networks",
        )
        q = MCQ(
            id=1,
            question="What is an epoch?",
            options={
                "A": "One complete pass through dataset",
                "B": "A single gradient update",
                "C": "Learning rate parameter",
                "D": "Batch size",
            },
            correct_option="A",
            explanation="An epoch is one full pass through the training data.",
            difficulty="Easy",
            source_reference=self.sample_source,
        )
        mcq_set = MCQSet(topic="Neural Networks", difficulty="Easy", questions=[q])
        dlg._on_mcqs_finished(mcq_set)

        # User selects option A
        dlg.option_radios["A"].setChecked(True)
        dlg._on_check_answer_clicked()

        self.assertTrue(q.is_correct)
        self.assertEqual(q.user_selected_option, "A")
        self.assertTrue(not dlg.next_q_btn.isHidden())

        # Advance to results
        dlg._on_next_question_clicked()
        self.assertEqual(dlg.stack.currentIndex(), 2)
        self.assertIn("1 / 1", dlg.score_details.text())
        dlg.close()

    def test_pdf_source_button_in_learning_result(self) -> None:
        dlg = SummaryDialog(
            learning_service=self.mock_service,
            book_ids=[1],
        )
        card = dlg._create_source_card(self.sample_source)
        self.assertIsNotNone(card)

        # Mock PdfPageViewerDialog exec
        with patch("app.gui.summary_dialog.PdfPageViewerDialog.exec") as mock_exec:
            dlg._open_pdf_viewer(self.sample_source)
            mock_exec.assert_called_once()
        dlg.close()


if __name__ == "__main__":
    unittest.main()
