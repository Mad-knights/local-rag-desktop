"""Unit and startup tests for the Phase 1 PySide6 GUI foundation.

TC-14: Existing Phase 1 GUI functionality continues to work after Phase 2.
"""

from __future__ import annotations

import unittest

from PySide6.QtWidgets import QApplication

from app.core.config import AppConfig
from app.gui.main_window import MainWindow


class TestGuiFoundation(unittest.TestCase):
    """TC-14: Verify configuration, window construction, layout controls,
    and clean close are unaffected by Phase 2 changes."""

    _app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls._app = existing if isinstance(existing, QApplication) else QApplication([])

    def test_app_config_defaults(self) -> None:
        config = AppConfig()
        self.assertEqual(config.app_name, "Personal Local AI Book Assistant")
        self.assertGreaterEqual(config.window_width, config.min_window_width)
        self.assertGreaterEqual(config.window_height, config.min_window_height)
        self.assertEqual(config.data_dir.name, "data")
        # Phase 2 additions
        self.assertEqual(config.books_dir.name, "books")
        self.assertEqual(config.db_path.name, "library.db")

    def test_main_window_layout_and_clean_close(self) -> None:
        config = AppConfig()
        window = MainWindow(config=config)

        self.assertEqual(window.windowTitle(), config.app_name)
        self.assertEqual(window.width(), config.window_width)
        self.assertEqual(window.height(), config.window_height)

        # Phase 2: add_book_button is ENABLED
        self.assertTrue(window.add_book_button.isEnabled())
        # Phase 13: settings_button, composer_input, and send_button are active and functional
        self.assertTrue(window.settings_button.isEnabled())
        self.assertTrue(window.composer_input.isEnabled())
        self.assertTrue(window.send_button.isEnabled())

        # Sidebar visibility toggle responds to menu action
        window.show()
        self._app.processEvents()
        self.assertTrue(window.sidebar.isVisible())

        window.toggle_sidebar_action.setChecked(False)
        self._app.processEvents()
        self.assertFalse(window.sidebar.isVisible())

        window.toggle_sidebar_action.setChecked(True)
        self._app.processEvents()
        self.assertTrue(window.sidebar.isVisible())

        # Clean close (also exercises BookRepository.close())
        self.assertTrue(window.close())


if __name__ == "__main__":
    unittest.main()
