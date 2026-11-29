"""Application entry point for the Personal Local AI Book Assistant."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.gui.main_window import MainWindow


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
    return app


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the desktop GUI application and run the Qt event loop."""
    config = AppConfig()
    app = create_application(config, argv)

    window = MainWindow(config=config)
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
