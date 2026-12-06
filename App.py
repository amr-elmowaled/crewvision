"""Entry point for the CrewVision PyQt6 desktop application."""

from __future__ import annotations

import sys

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from ui.main_window import CrewVisionMainWindow
from ui.theme import ensure_app_fonts


def create_application(argv: list[str] | None = None) -> tuple[QApplication, CrewVisionMainWindow]:
    """Create or reuse the QApplication and construct the main CrewVision window."""
    app = QApplication.instance() or QApplication(argv or sys.argv)
    ensure_app_fonts()
    app.setApplicationName("CrewVision")
    app.setFont(QFont("Segoe UI", 10))
    window = CrewVisionMainWindow()
    return app, window


def main() -> int:
    """Launch the CrewVision desktop GUI event loop."""
    app, window = create_application(sys.argv)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
