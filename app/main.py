"""Application entry point for the Personal Local AI Book Assistant."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette

from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.gui.main_window import MainWindow



def _fit_to_screen(window: MainWindow) -> None:
    """Keep the window inside the usable screen area on small or scaled laptops."""
    screen = window.screen() or QApplication.primaryScreen()
    geo = screen.availableGeometry()
    window.setMinimumSize(
        min(window.minimumWidth(), int(geo.width() * 0.8)),
        min(window.minimumHeight(), int(geo.height() * 0.8)),
    )
    window.resize(
        min(1200, int(geo.width() * 0.92)),
        min(760, int(geo.height() * 0.92)),
    )
    window.move(geo.center() - window.rect().center())


def _apply_light_theme(app: QApplication) -> None:
    """Force an identical light look on every machine, regardless of Windows theme."""
    app.setStyle("Fusion")  # same rendering engine everywhere

    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):
        hints.setColorScheme(Qt.ColorScheme.Light)

    
    R = QPalette.ColorRole
    p = QPalette()
    p.setColor(R.Window, QColor("#f3f4f6"))
    p.setColor(R.WindowText, QColor("#111827"))
    p.setColor(R.Base, QColor("#ffffff"))
    p.setColor(R.AlternateBase, QColor("#f9fafb"))
    p.setColor(R.Text, QColor("#111827"))
    p.setColor(R.PlaceholderText, QColor("#6b7280"))
    p.setColor(R.Button, QColor("#ffffff"))
    p.setColor(R.ButtonText, QColor("#111827"))
    p.setColor(R.ToolTipBase, QColor("#ffffff"))
    p.setColor(R.ToolTipText, QColor("#111827"))
    p.setColor(R.Highlight, QColor("#2563eb"))
    p.setColor(R.HighlightedText, QColor("#ffffff"))
    p.setColor(R.Link, QColor("#2563eb"))
    app.setPalette(p)

def create_application(
    config: AppConfig,
    argv: Sequence[str] | None = None,
) -> QApplication:
    """Create and configure the Qt application instance."""
    args = list(argv) if argv is not None else sys.argv
    app = QApplication(args)
    app.setApplicationName(config.app_name)
    app.setApplicationVersion(config.app_version)
    app.setOrganizationName(config.organization_name)
    _apply_light_theme(app)
    return app


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the desktop GUI application and run the Qt event loop."""
    config = AppConfig()
    app = create_application(config, argv)

    window = MainWindow(config=config)
    _fit_to_screen(window)
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
