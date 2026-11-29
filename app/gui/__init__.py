"""PySide6 desktop GUI components."""

from app.gui.chat_message import ChatMessageWidget, CitationPillButton
from app.gui.chat_widget import ChatWidget
from app.gui.main_window import MainWindow
from app.gui.model_settings_dialog import ModelSettingsDialog
from app.gui.pdf_viewer import PdfViewerWidget

__all__ = [
    "MainWindow",
    "PdfViewerWidget",
    "ChatWidget",
    "ChatMessageWidget",
    "CitationPillButton",
    "ModelSettingsDialog",
]
