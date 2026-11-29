"""Modal dialog for viewing, clearing, and rebuilding conversation memory and rolling summaries."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.memory.context_manager import ConversationContextManager
from app.memory.models import ConversationMemory


class ConversationMemoryDialog(QDialog):
    """Visual dialog allowing users to inspect, clear, and rebuild conversational memory."""

    def __init__(
        self,
        conversation_id: int,
        context_manager: ConversationContextManager,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.conversation_id = conversation_id
        self.context_manager = context_manager
        self.setWindowTitle(f"Conversation Memory — Thread #{conversation_id}")
        self.resize(680, 520)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.memory = self.context_manager.get_or_create_memory(self.conversation_id)

        # Header Info Card
        header_frame = QFrame(self)
        header_frame.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px;")
        header_layout = QVBoxLayout(header_frame)
        header_layout.setSpacing(4)

        topic_label = QLabel(
            f"<b>Active Discussion Focus:</b> <span style='color: #58a6ff;'>{self.memory.current_topic or 'General'}</span>",
            header_frame,
        )
        topic_label.setStyleSheet("font-size: 13px; color: #c9d1d9;")
        header_layout.addWidget(topic_label)

        if self.memory.previous_topic:
            prev_label = QLabel(
                f"<b>Previous Topic:</b> <span style='color: #8b949e;'>{self.memory.previous_topic}</span>",
                header_frame,
            )
            prev_label.setStyleSheet("font-size: 11px; color: #8b949e;")
            header_layout.addWidget(prev_label)

        stats_label = QLabel(
            f"Processed Turns: <b>{self.memory.turn_count}</b> | Tracked Entities: <b>{len(self.memory.entities)}</b> | Source References: <b>{len(self.memory.source_provenance)}</b>",
            header_frame,
        )
        stats_label.setStyleSheet("font-size: 11px; color: #3fb950;")
        header_layout.addWidget(stats_label)
        layout.addWidget(header_frame)

        # Rolling Summary Section
        summary_title = QLabel("Rolling Conversation Summary:", self)
        summary_title.setStyleSheet("font-weight: 600; font-size: 12px; color: #c9d1d9;")
        layout.addWidget(summary_title)

        self.summary_edit = QTextEdit(self)
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setFixedHeight(120)
        self.summary_edit.setStyleSheet(
            "background-color: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 6px; font-size: 12px;"
        )
        self.summary_edit.setText(self.memory.rolling_summary or "No summary accumulated yet.")
        layout.addWidget(self.summary_edit)

        # Tracked Entities Table
        entities_title = QLabel("Tracked Concepts & Entities:", self)
        entities_title.setStyleSheet("font-weight: 600; font-size: 12px; color: #c9d1d9;")
        layout.addWidget(entities_title)

        self.entities_table = QTableWidget(len(self.memory.entities), 3, self)
        self.entities_table.setHorizontalHeaderLabels(["Entity / Concept", "Category", "Mentions"])
        self.entities_table.horizontalHeader().setStretchLastSection(True)
        self.entities_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.entities_table.setStyleSheet(
            """
            QTableWidget {
                background-color: #0d1117;
                color: #c9d1d9;
                gridline-color: #21262d;
                border: 1px solid #30363d;
                border-radius: 6px;
            }
            QHeaderView::section {
                background-color: #161b22;
                color: #8b949e;
                font-weight: bold;
                padding: 4px;
                border: 1px solid #21262d;
            }
            """
        )

        for row, ent in enumerate(self.memory.entities):
            self.entities_table.setItem(row, 0, QTableWidgetItem(ent.name))
            self.entities_table.setItem(row, 1, QTableWidgetItem(ent.category))
            self.entities_table.setItem(row, 2, QTableWidgetItem(str(ent.mention_count)))

        self.entities_table.setColumnWidth(0, 260)
        self.entities_table.setColumnWidth(1, 140)
        self.entities_table.setColumnWidth(2, 80)
        layout.addWidget(self.entities_table, stretch=1)

        # Action Buttons
        btn_layout = QHBoxLayout()

        rebuild_btn = QPushButton("Rebuild Summary", self)
        rebuild_btn.setToolTip("Re-synthesize summary from past conversation messages")
        rebuild_btn.clicked.connect(self._on_rebuild_summary)
        btn_layout.addWidget(rebuild_btn)

        clear_btn = QPushButton("Clear Memory", self)
        clear_btn.setStyleSheet("color: #f85149;")
        clear_btn.setToolTip("Clear memory state without deleting actual messages")
        clear_btn.clicked.connect(self._on_clear_memory)
        btn_layout.addWidget(clear_btn)

        btn_layout.addStretch(1)

        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

    def _on_rebuild_summary(self) -> None:
        """Trigger memory reconstruction from raw conversation messages."""
        self.memory = self.context_manager.rebuild_summary(self.conversation_id)
        self.summary_edit.setText(self.memory.rolling_summary or "No summary accumulated yet.")
        self._refresh_entities()
        QMessageBox.information(
            self,
            "Memory Rebuilt",
            "Conversation memory and rolling summary have been reconstructed successfully.",
        )

    def _on_clear_memory(self) -> None:
        """Clear memory state for this conversation."""
        reply = QMessageBox.question(
            self,
            "Clear Memory Confirmation",
            "Are you sure you want to clear conversation memory?\n\n"
            "This will reset tracked topics and rolling summaries, but will NOT delete your message history.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.context_manager.clear_memory(self.conversation_id)
            self.memory = ConversationMemory(conversation_id=self.conversation_id)
            self.summary_edit.setText("Memory cleared.")
            self._refresh_entities()

    def _refresh_entities(self) -> None:
        self.entities_table.setRowCount(len(self.memory.entities))
        for row, ent in enumerate(self.memory.entities):
            self.entities_table.setItem(row, 0, QTableWidgetItem(ent.name))
            self.entities_table.setItem(row, 1, QTableWidgetItem(ent.category))
            self.entities_table.setItem(row, 2, QTableWidgetItem(str(ent.mention_count)))
