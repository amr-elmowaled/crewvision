"""Main CrewVision desktop window hosting the 6-page sidebar shell."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QHBoxLayout, QMainWindow, QStackedWidget, QWidget

from analytics.pipeline import AnalyticsPipeline
from db import DatabaseSettings, SilverEventWriter, load_database_settings
from ui.pages.analytics_page import AnalyticsPage
from ui.pages.overview_page import OverviewPage
from ui.pages.placeholder_page import PlaceholderPage
from ui.pages.settings_page import SettingsPage
from ui.pages.staff_page import StaffPage
from ui.pages.tables_page import TablesPage
from ui.theme import APP_STYLESHEET
from ui.widgets.floor_map_2d import FloorMap2DWidget
from ui.widgets.sidebar import SidebarWidget

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "vision" / "config.json"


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
        # Two isolated analytics pipelines so Simulator data and Live Stream data NEVER mix
        self._pipelines: dict[str, AnalyticsPipeline] = {
            "cv_engine": (
                AnalyticsPipeline.from_config_file(_DEFAULT_CONFIG_PATH)
                if _DEFAULT_CONFIG_PATH.exists()
                else AnalyticsPipeline()
            ),
            "simple_generator": (
                AnalyticsPipeline.from_config_file(_DEFAULT_CONFIG_PATH)
                if _DEFAULT_CONFIG_PATH.exists()
                else AnalyticsPipeline()
            ),
        }
        self._active_source: str = "cv_engine"
        self.analytics_pipeline: AnalyticsPipeline = self._pipelines[self._active_source]
        # In-memory Silver event queue ready for PostgreSQL Silver DB Writer (APP-04)
        self.silver_event_queue: deque[dict] = deque(maxlen=2000)
        # Background PostgreSQL writer drains only real `cv_engine` events off the UI thread.
        self._db_settings: DatabaseSettings = load_database_settings()
        self.db_writer: SilverEventWriter | None = None
        if self._db_settings.enabled:
            self.db_writer = SilverEventWriter(
                settings=self._db_settings,
                event_queue=self.silver_event_queue,
                config_path=_DEFAULT_CONFIG_PATH,
            )
            self.db_writer.start()
        self._source_has_scenes: dict[str, bool] = {"cv_engine": False, "simple_generator": False}

        self._init_default_pages()

        self._ui_refresh_timer = QTimer(self)
        self._ui_refresh_timer.setInterval(1000)  # 1 Hz live UI refresh (keeps PyQt6 smooth)
        self._ui_refresh_timer.timeout.connect(self._refresh_live_pages)
        self._ui_refresh_timer.start()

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
        settings_page.mapped_entities_ready.connect(overview_page.update_2d_floor_entities)
        settings_page.generator_scene_ready.connect(lambda s: self._on_scene_from_source("simple_generator", s))
        settings_page.cv_scene_ready.connect(lambda s: self._on_scene_from_source("cv_engine", s))
        settings_page.stream_source_changed.connect(self._on_pipeline_source_changed)
        settings_page.config_updated.connect(self._on_settings_config_updated)

        self._overview_page = overview_page
        self._tables_page = tables_page
        self._staff_page = staff_page
        self._analytics_page = analytics_page
        self._settings_page = settings_page

        # Sync initial pipeline mode from SettingsPage radio selection & seed 2D maps
        self._active_source = settings_page.source_mode()
        self.analytics_pipeline = self._pipelines[self._active_source]
        settings_page._update_summary_and_preview_map()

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

    def _on_settings_config_updated(self) -> None:
        """Sync both pipelines and PostgreSQL config.* when SettingsPage changes calibration/tables."""
        if _DEFAULT_CONFIG_PATH.exists():
            for pipeline in self._pipelines.values():
                pipeline.reload_config_file(_DEFAULT_CONFIG_PATH)
        # Request async DB sync so saving Settings never blocks the PyQt6 event loop.
        if self.db_writer is not None:
            self.db_writer.request_config_sync()

    def closeEvent(self, event) -> None:  # noqa: N802
        """Flush and stop the background SilverEventWriter cleanly before window teardown."""
        if self.db_writer is not None:
            self.db_writer.stop(timeout=2.0)
        super().closeEvent(event)

    def _on_pipeline_source_changed(self, mode: str) -> None:
        """Switch active analytics pipeline when the Settings radio button toggles Simulator <-> Live Stream."""
        if mode not in self._pipelines:
            return
        self._active_source = mode
        self.analytics_pipeline = self._pipelines[mode]
        self._refresh_live_pages(force=True)

    def _on_live_scene(self, scene) -> None:
        """Convenience hook routing a Scene into whichever pipeline is currently active."""
        self._on_scene_from_source(self._active_source, scene)

    def _on_scene_from_source(self, source: str, scene) -> None:
        """Process incoming Scene only if it belongs to the currently selected pipeline source."""
        if source != self._active_source or source not in self._pipelines:
            return
        result = self._pipelines[source].process_scene(scene)
        self._source_has_scenes[source] = True
        # Persist real Live Stream ("cv_engine") events only, unless CREWVISION_DB_ALLOW_SIMULATOR=true.
        if source == "cv_engine" or (
            source == "simple_generator" and self._db_settings.allow_simulator
        ):
            for ev in result.events:
                # Ready for PostgreSQL Silver DB Writer (APP-04) to drain asynchronously
                self.silver_event_queue.append(ev.to_dict())

    def _refresh_live_pages(self, force: bool = False) -> None:
        """Push live KPI snapshots from the active pipeline (Simulator or Live Stream) to all 4 pages."""
        if not force and not self._source_has_scenes.get(self._active_source, False):
            return
        pipe = self.analytics_pipeline
        branch_lbl = (
            "Main Hall — Simulator" if self._active_source == "simple_generator" else "Main Hall — Live Stream"
        )
        self._overview_page.apply_snapshot(
            pipe.build_overview_snapshot(
                branch_name=branch_lbl,
                selected_table_id=self._overview_page.selected_table_id(),
            )
        )
        self._tables_page.apply_snapshot(
            pipe.build_tables_snapshot(
                branch_name=branch_lbl,
                selected_table_id=self._tables_page.selected_table_id(),
            )
        )
        self._staff_page.apply_snapshot(
            pipe.build_staff_snapshot(
                branch_name=branch_lbl,
                selected_staff_id=getattr(self._staff_page, "_selected_staff_id", None),
            )
        )
        self._analytics_page.apply_snapshot(
            pipe.build_analytics_snapshot(branch_name=branch_lbl)
        )
