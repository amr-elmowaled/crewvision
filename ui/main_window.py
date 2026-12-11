"""Main CrewVision desktop window hosting the 6-page sidebar shell."""

from __future__ import annotations

from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QHBoxLayout, QMainWindow, QStackedWidget, QWidget

from ui.pages.analytics_page import AnalyticsPage
from ui.pages.overview_page import OverviewPage
from ui.pages.placeholder_page import PlaceholderPage
from ui.pages.settings_page import SettingsPage
from ui.pages.staff_page import StaffPage
from ui.pages.tables_page import TablesPage
from ui.theme import APP_STYLESHEET
from ui.widgets.floor_map_2d import FloorMap2DWidget
from ui.widgets.sidebar import SidebarWidget


class CrewVisionMainWindow(QMainWindow):
    """Top-level window coordinating sidebar navigation and the 6 CrewVision pages."""

    PAGE_ORDER = ("overview", "live_view", "tables", "staff", "analytics", "settings")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("CrewVision — Restaurant Analytics & Monitoring")
        self._initial_frame_checked = False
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
        self.fit_to_screen()

    def fit_to_screen(self) -> None:
        """Size and center the window inside the current screen's available work area."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            self.setMinimumSize(840, 540)
            self.resize(1280, 720)
            return

        avail = screen.availableGeometry()
        # Reserve margin for OS title bar and window frame borders
        max_client_w = max(640, avail.width() - 28)
        max_client_h = max(460, avail.height() - 56)

        min_w = min(840, max_client_w)
        min_h = min(520, max_client_h)
        self.setMinimumSize(min_w, min_h)

        target_w = min(1360, max_client_w, max(min_w, int(avail.width() * 0.90)))
        target_h = min(820, max_client_h, max(min_h, int(avail.height() * 0.88)))
        self.resize(target_w, target_h)

        x = avail.left() + max(8, (avail.width() - target_w) // 2)
        y = avail.top() + max(8, (avail.height() - target_h - 32) // 2)
        self.move(x, y)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._initial_frame_checked:
            self._initial_frame_checked = True
            self._clamp_frame_to_screen()

    def _clamp_frame_to_screen(self) -> None:
        """Ensure realized OS window borders and title bar fit completely on screen."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        frame = self.frameGeometry()
        if frame.height() > avail.height() or frame.width() > avail.width():
            new_w = max(self.minimumWidth(), self.width() - max(0, frame.width() - avail.width() + 8))
            new_h = max(self.minimumHeight(), self.height() - max(0, frame.height() - avail.height() + 8))
            self.resize(new_w, new_h)
            frame = self.frameGeometry()

        dx = 0
        dy = 0
        if frame.right() > avail.right():
            dx = avail.right() - frame.right()
        elif frame.left() < avail.left():
            dx = avail.left() - frame.left()
        if frame.bottom() > avail.bottom():
            dy = avail.bottom() - frame.bottom()
        elif frame.top() < avail.top():
            dy = avail.top() - frame.top()
        if dx or dy:
            self.move(self.x() + dx, self.y() + dy)

    def _init_default_pages(self) -> None:
        overview_page = OverviewPage()
        overview_page.navigate_requested.connect(self.navigate_to)

        tables_page = TablesPage()
        tables_page.navigate_requested.connect(self.navigate_to)

        analytics_page = AnalyticsPage()
        analytics_page.navigate_requested.connect(self.navigate_to)

        staff_page = StaffPage()
        staff_page.navigate_requested.connect(self.navigate_to)

        zone_coverage_map = FloorMap2DWidget()
        staff_page.set_zone_coverage_widget(zone_coverage_map)

        settings_page = SettingsPage()
        settings_page.mapped_entities_ready.connect(zone_coverage_map.update_mapped_entities)

        defaults = {
            "overview": overview_page,
            "live_view": PlaceholderPage(
                "Live View",
                "Real-time RTSP camera stream and detection overlays",
                "Mahmoud Essam",
                "live_view",
            ),
            "tables": tables_page,
            "staff": staff_page,
            "analytics": analytics_page,
            "settings": settings_page,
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
