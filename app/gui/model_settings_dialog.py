"""Dialog allowing users to configure local LLM model and RAG retrieval settings."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)

from app.ai.ollama_manager import OllamaManager


class ModelSettingsDialog(QDialog):
    """Configuration modal for AI inference parameters, models, and retrieval thresholds."""

    def __init__(
        self,
        ollama_manager: OllamaManager,
        current_model: str,
        temperature: float,
        context_window: int,
        max_tokens: int,
        top_k: int,
        min_similarity: float,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.ollama_manager = ollama_manager
        self.setWindowTitle("AI & Retrieval Settings")
        self.setMinimumWidth(460)

        self._setup_ui(
            current_model=current_model,
            temperature=temperature,
            context_window=context_window,
            max_tokens=max_tokens,
            top_k=top_k,
            min_similarity=min_similarity,
        )

    def _setup_ui(
        self,
        current_model: str,
        temperature: float,
        context_window: int,
        max_tokens: int,
        top_k: int,
        min_similarity: float,
    ) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(14)

        # 1. Local LLM Group
        llm_group = QGroupBox("Local LLM Configuration", self)
        llm_layout = QFormLayout(llm_group)
        llm_layout.setSpacing(10)

        # Model Selector
        self.model_combo = QComboBox(llm_group)
        self.model_combo.setEditable(True)
        try:
            installed = self.ollama_manager.list_installed_models()
            for m in installed:
                self.model_combo.addItem(f"{m.name} ({m.human_size()})", m.name)
        except Exception:
            self.model_combo.addItem(current_model, current_model)

        # Select current model if available
        index = self.model_combo.findData(current_model)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
        else:
            self.model_combo.setEditText(current_model)

        llm_layout.addRow("Model Name:", self.model_combo)

        # Storage location label
        storage_label = QLabel(str(self.ollama_manager.models_dir), llm_group)
        storage_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        llm_layout.addRow("Model Storage:", storage_label)

        # Temperature
        self.temp_spin = QDoubleSpinBox(llm_group)
        self.temp_spin.setRange(0.0, 1.0)
        self.temp_spin.setSingleStep(0.05)
        self.temp_spin.setValue(temperature)
        llm_layout.addRow("Temperature (0.0=deterministic, 1.0=creative):", self.temp_spin)

        # Context Window
        self.context_spin = QSpinBox(llm_group)
        self.context_spin.setRange(1024, 8192)
        self.context_spin.setSingleStep(512)
        self.context_spin.setValue(context_window)
        llm_layout.addRow("Context Window (tokens):", self.context_spin)

        # Max Tokens
        self.max_tokens_spin = QSpinBox(llm_group)
        self.max_tokens_spin.setRange(128, 2048)
        self.max_tokens_spin.setSingleStep(64)
        self.max_tokens_spin.setValue(max_tokens)
        llm_layout.addRow("Max Generation (tokens):", self.max_tokens_spin)

        main_layout.addWidget(llm_group)

        # 2. Retrieval Group
        rag_group = QGroupBox("Vector Retrieval Parameters", self)
        rag_layout = QFormLayout(rag_group)
        rag_layout.setSpacing(10)

        # Top K
        self.top_k_spin = QSpinBox(rag_group)
        self.top_k_spin.setRange(1, 20)
        self.top_k_spin.setValue(top_k)
        rag_layout.addRow("Retrieval Top-K (chunks):", self.top_k_spin)

        # Similarity threshold
        self.sim_spin = QDoubleSpinBox(rag_group)
        self.sim_spin.setRange(-1.0, 1.0)
        self.sim_spin.setSingleStep(0.05)
        self.sim_spin.setValue(min_similarity)
        rag_layout.addRow("Minimum Similarity Threshold:", self.sim_spin)

        main_layout.addWidget(rag_group)

        # Dialog Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            Qt.Orientation.Horizontal,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        main_layout.addWidget(buttons)

    def get_settings(self) -> dict[str, object]:
        """Return the user-selected settings dict."""
        chosen_model = self.model_combo.currentData() or self.model_combo.currentText().split()[0]
        return {
            "model": chosen_model,
            "temperature": self.temp_spin.value(),
            "context_window": self.context_spin.value(),
            "max_tokens": self.max_tokens_spin.value(),
            "top_k": self.top_k_spin.value(),
            "min_similarity": self.sim_spin.value(),
        }
