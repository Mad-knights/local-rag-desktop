"""Modal dialog presenting detailed RAG diagnostic trace, intent analysis, retrieval scores, and grounding metrics."""

from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class RagDiagnosticsDialog(QDialog):
    """Detailed visual inspector for the most recent RAG query and retrieval execution."""

    def __init__(self, diagnostics: dict[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.diagnostics = diagnostics or {}
        self.setWindowTitle("RAG Diagnostics & Retrieval Trace")
        self.resize(780, 560)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        # 1. Query & Intent Header Frame
        query_info = self.diagnostics.get("query", {})
        retrieval_info = self.diagnostics.get("retrieval", {})

        top_frame = QFrame(self)
        top_frame.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 8px;")
        top_layout = QVBoxLayout(top_frame)
        top_layout.setSpacing(6)

        # Row 1: Intent & Mode Badges
        badge_layout = QHBoxLayout()
        intent = query_info.get("intent", "N/A").upper()
        mode = retrieval_info.get("mode", "hybrid").upper()
        rerank = "ON" if retrieval_info.get("reranker_used") else "OFF"
        prep_time = self.diagnostics.get("total_prep_ms", 0.0)

        intent_badge = QLabel(f"Intent: {intent}", top_frame)
        intent_badge.setStyleSheet("background-color: #1f6feb; color: white; border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;")
        badge_layout.addWidget(intent_badge)

        mode_badge = QLabel(f"Mode: {mode}", top_frame)
        mode_badge.setStyleSheet("background-color: #238636; color: white; border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;")
        badge_layout.addWidget(mode_badge)

        rerank_badge = QLabel(f"Reranker: {rerank}", top_frame)
        rerank_badge.setStyleSheet("background-color: #6e7681; color: white; border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 11px;")
        badge_layout.addWidget(rerank_badge)

        time_badge = QLabel(f"Prep Latency: {prep_time} ms", top_frame)
        time_badge.setStyleSheet("color: #8b949e; font-size: 11px; margin-left: 6px;")
        badge_layout.addWidget(time_badge)

        badge_layout.addStretch(1)
        top_layout.addLayout(badge_layout)

        # Row 2: Query Text
        orig_q = query_info.get("original", "None")
        eff_q = query_info.get("effective", orig_q)
        q_label = QLabel(f"<b>Query:</b> {orig_q}", top_frame)
        q_label.setStyleSheet("color: #c9d1d9; font-size: 12px;")
        top_layout.addWidget(q_label)

        if eff_q != orig_q:
            eff_label = QLabel(f"<b>Resolved (Follow-up):</b> {eff_q}", top_frame)
            eff_label.setStyleSheet("color: #58a6ff; font-size: 11px;")
            top_layout.addWidget(eff_label)

        sub_queries = query_info.get("sub_queries", [])
        if len(sub_queries) > 1:
            subs_str = " | ".join(sub_queries)
            sub_label = QLabel(f"<b>Decomposed Sub-queries:</b> {subs_str}", top_frame)
            sub_label.setStyleSheet("color: #a371f7; font-size: 11px;")
            top_layout.addWidget(sub_label)

        # Row 3: Conversation Memory & Follow-up Trace (Phase 9)
        memory_info = self.diagnostics.get("memory", {})
        if memory_info:
            mem_topic = memory_info.get("current_topic") or "General"
            is_shift = "Yes (Topic Shift)" if memory_info.get("is_topic_change") else "No"
            is_follow = "Yes" if memory_info.get("is_follow_up") else "No"
            confidence = str(memory_info.get("resolution_confidence", "none")).upper()
            mem_tokens = memory_info.get("memory_tokens", 0)
            rolling_sum = memory_info.get("rolling_summary", "")

            mem_label = QLabel(
                f"<b>Memory Focus:</b> {mem_topic} | <b>Follow-up:</b> {is_follow} ({confidence}) | <b>Topic Shift:</b> {is_shift} | <b>Memory Tokens:</b> {mem_tokens}",
                top_frame,
            )
            mem_label.setStyleSheet("color: #3fb950; font-size: 11px;")
            top_layout.addWidget(mem_label)

            if rolling_sum:
                sum_label = QLabel(f"<b>Active Summary:</b> {rolling_sum.replace(chr(10), ' • ')}", top_frame)
                sum_label.setStyleSheet("color: #8b949e; font-size: 11px;")
                top_layout.addWidget(sum_label)

        layout.addWidget(top_frame)

        # 2. Retrieved Context Chunks Table
        chunks_label = QLabel("PDF Source References & Retrieved Context Chunks:", self)
        chunks_label.setStyleSheet("font-weight: 600; font-size: 12px; color: #c9d1d9;")
        layout.addWidget(chunks_label)

        self._chunks_data = self.diagnostics.get("chunks", [])
        self.table = QTableWidget(len(self._chunks_data), 7, self)
        self.table.setHorizontalHeaderLabels([
            "ID", "Book", "Pages", "Method", "Score", "PDF Status", "Excerpt Snippet"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemDoubleClicked.connect(lambda _: self._open_selected_page())
        self.table.setStyleSheet(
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

        for row, c in enumerate(self._chunks_data):
            self.table.setItem(row, 0, QTableWidgetItem(str(c.get("chunk_id", ""))))
            self.table.setItem(row, 1, QTableWidgetItem(str(c.get("book", ""))))
            self.table.setItem(row, 2, QTableWidgetItem(str(c.get("pages", ""))))
            self.table.setItem(row, 3, QTableWidgetItem(str(c.get("method", "")).upper()))
            self.table.setItem(row, 4, QTableWidgetItem(f"{c.get('similarity_score', 0.0):.4f}"))

            pdf_path = c.get("pdf_path", "")
            from pathlib import Path
            file_ok = bool(pdf_path and Path(pdf_path).is_file())
            status_text = "Available" if file_ok else ("Missing" if pdf_path else "Unspecified")
            self.table.setItem(row, 5, QTableWidgetItem(status_text))
            self.table.setItem(row, 6, QTableWidgetItem(str(c.get("snippet", ""))))

        self.table.setColumnWidth(0, 45)
        self.table.setColumnWidth(1, 140)
        self.table.setColumnWidth(2, 70)
        self.table.setColumnWidth(3, 75)
        self.table.setColumnWidth(4, 70)
        self.table.setColumnWidth(5, 85)
        layout.addWidget(self.table, stretch=1)

        # 3. Grounding & Citations Summary
        val_info = self.diagnostics.get("validation", {})
        if val_info:
            grounding_score = val_info.get("grounding_score", 1.0) * 100.0
            total_cits = val_info.get("total_citations", 0)
            valid_cits = val_info.get("valid_citations", 0)
            invalid_list = val_info.get("invalid_citations", [])

            val_frame = QFrame(self)
            val_frame.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 6px;")
            val_layout = QHBoxLayout(val_frame)
            val_layout.setContentsMargins(8, 4, 8, 4)

            g_label = QLabel(f"Grounding Score: <b>{grounding_score:.0f}%</b> ({valid_cits}/{total_cits} citations verified)", val_frame)
            g_color = "#3fb950" if grounding_score >= 80 else "#d29922"
            g_label.setStyleSheet(f"color: {g_color}; font-size: 11px;")
            val_layout.addWidget(g_label)

            if invalid_list:
                inv_label = QLabel(f"Unverified Citations: {', '.join(invalid_list)}", val_frame)
                inv_label.setStyleSheet("color: #f85149; font-size: 11px;")
                val_layout.addWidget(inv_label)

            val_layout.addStretch(1)
            layout.addWidget(val_frame)

        # 4. Action buttons
        btn_layout = QHBoxLayout()

        self.open_page_btn = QPushButton("Open Selected Page", self)
        self.open_page_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #1f6feb;
                color: #ffffff;
                border: 1px solid #388bfd;
                border-radius: 4px;
                padding: 4px 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #388bfd;
            }
            """
        )
        self.open_page_btn.clicked.connect(self._open_selected_page)
        btn_layout.addWidget(self.open_page_btn)

        copy_btn = QPushButton("Copy Trace as JSON", self)
        copy_btn.clicked.connect(self._copy_json)
        btn_layout.addWidget(copy_btn)

        btn_layout.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)

    def _open_selected_page(self) -> None:
        """Open the selected row's PDF source page in the dedicated PDF page viewer."""
        row = self.table.currentRow()
        if row < 0 and self._chunks_data:
            row = 0

        if row < 0 or row >= len(self._chunks_data):
            return

        chunk = self._chunks_data[row]
        pdf_path = chunk.get("pdf_path", "")
        start_page = chunk.get("start_page", 1)
        book_title = chunk.get("book", "PDF Document")
        snippet = chunk.get("snippet", "")

        from pathlib import Path
        from PySide6.QtWidgets import QMessageBox
        from app.gui.pdf_page_viewer import PdfPageViewerDialog

        if not pdf_path or not Path(pdf_path).is_file():
            QMessageBox.warning(
                self,
                "PDF File Unavailable",
                f"Unable to open this PDF page.\n\nThe original PDF file for '{book_title}' is unavailable or missing:\n{pdf_path}",
            )
            return

        viewer = PdfPageViewerDialog(
            pdf_path=pdf_path,
            page_number=start_page,
            book_title=book_title,
            chunk_text=snippet,
            parent=self,
        )
        viewer.exec()

    def _copy_json(self) -> None:
        """Copy diagnostic dictionary to system clipboard."""
        raw_json = json.dumps(self.diagnostics, indent=2)
        clipboard = QApplication.clipboard()
        if clipboard:
            clipboard.setText(raw_json)
