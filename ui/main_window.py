"""Main CrewVision desktop window hosting the 6-page sidebar shell."""

from __future__ import annotations

from PyQt6.QtWidgets import QHBoxLayout, QMainWindow, QStackedWidget, QWidget

from ui.pages.placeholder_page import PlaceholderPage
from ui.theme import APP_STYLESHEET
from ui.widgets.sidebar import SidebarWidget


class CrewVisionMainWindow(QMainWindow):
    """Top-level window coordinating sidebar navigation and the 6 CrewVision pages."""

    PAGE_ORDER = ("overview", "live_view", "tables", "staff", "analytics", "settings")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("CrewVision — Restaurant Analytics & Monitoring")
        self.resize(1380, 860)
        self.setMinimumSize(1120, 720)
        self.setStyleSheet(APP_STYLESHEET)

        central = QWidget()
        central.setObjectName("MainCanvas")
        self.setCentralWidget(central)

        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sidebar = SidebarWidget()
        root.addWidget(self.sidebar)

        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)

        self._pages: dict[str, QWidget] = {}
        self._init_default_pages()

        self.sidebar.page_selected.connect(self.navigate_to)
        self.navigate_to("overview")

    def _init_default_pages(self) -> None:
        defaults = {
            "overview": PlaceholderPage(
                "Restaurant Overview",
                "Real-time floor map, alerts, and camera health",
                "Ahmed Belal",
                "overview",
            ),
            "live_view": PlaceholderPage(
                "Live View",
                "Real-time RTSP camera stream and detection overlays",
                "Mahmoud Essam",
                "live_view",
            ),
            "tables": PlaceholderPage(
                "Tables",
                "Occupancy status, table zone configuration, and stay duration",
                "Mahmoud Essam",
                "tables",
            ),
            "staff": PlaceholderPage(
                "Staff",
                "Team activity, observed presence, and floor coverage",
                "Abdullah Lababidi",
                "staff",
            ),
            "analytics": PlaceholderPage(
                "Analytics",
                "Understand activity across your restaurant",
                "Ahmed Belal",
                "analytics",
            ),
            "settings": PlaceholderPage(
                "Settings",
                "Camera configuration, homography calibration, and system preferences",
                "Abdullah Lababidi",
                "settings",
            ),
        }
        for key in self.PAGE_ORDER:
            widget = defaults[key]
            self._pages[key] = widget
            self.stack.addWidget(widget)

    def set_page(self, key: str, widget: QWidget) -> None:
        """Replace a registered page slot with a concrete implementation."""
        if key not in self._pages:
            raise KeyError(f"Unknown CrewVision route key: {key!r}")
        old = self._pages[key]
        idx = self.stack.indexOf(old)
        was_current = self.stack.currentWidget() is old
        self.stack.removeWidget(old)
        old.deleteLater()
        self._pages[key] = widget
        self.stack.insertWidget(idx, widget)
        if was_current:
            self.stack.setCurrentWidget(widget)

    def page(self, key: str) -> QWidget:
        """Return the widget currently registered for ``key``."""
        return self._pages[key]

    def current_page_key(self) -> str:
        """Return the route key of the currently visible page."""
        current = self.stack.currentWidget()
        for key, widget in self._pages.items():
            if widget is current:
                return key
        return "overview"

    def navigate_to(self, key: str) -> None:
        """Switch the active page and sync the sidebar highlight."""
        if key not in self._pages:
            return
        self.stack.setCurrentWidget(self._pages[key])
        self.sidebar.set_current_page(key)
