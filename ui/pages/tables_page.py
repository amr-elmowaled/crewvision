"""Tables page: occupancy grid, floor map toggle, and observed service activity."""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.data_models import SampleDataProvider, TableState, TableStatus, TablesSnapshot
from ui.theme import Colors, make_vector_icon
from ui.widgets.cards import (
    CardFrame,
    CleanComboBox,
    IconBadge,
    KpiCard,
    PillToggleButton,
    StatusPill,
    TableTileButton,
    relayout_kpi_grid,
)
from ui.widgets.charts import SmoothAreaChartWidget
from ui.widgets.floor_map import LiveFloorMapWidget

PAGE_SIZE = 12

_FILTERS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("occupied", "Occupied"),
    ("available", "Available"),
    ("needs_attention", "Needs Attention"),
)


def _matches_filter(table: TableState, key: str) -> bool:
    if key == "all":
        return True
    if key == "occupied":
        return table.status != TableStatus.AVAILABLE
    if key == "available":
        return table.status == TableStatus.AVAILABLE
    if key == "needs_attention":
        return table.status == TableStatus.NEEDS_ATTENTION
    return True


class _OccupancyLegendRow(QWidget):
    """Small color dot + label + value used beside the Occupancy Today chart."""

    def __init__(self, color_hex: str, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        dot = QFrame()
        dot.setFixedSize(10, 10)
        dot.setStyleSheet(f"background-color: {color_hex}; border-radius: 5px; border: none;")
        layout.addWidget(dot)

        self._label = QLabel(label)
        self._label.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 12px; border: none; background: transparent;"
        )
        layout.addWidget(self._label, stretch=1)

    def set_text(self, label: str) -> None:
        self._label.setText(label)


class TablesPage(QWidget):
    """CrewVision Tables page: occupancy grid / floor map, filters, and table detail."""

    navigate_requested = pyqtSignal(str)
    table_selected = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._snapshot: TablesSnapshot = SampleDataProvider.get_tables()
        self._selected_table_id: int = self._snapshot.selected_table_id
        self._active_filter: str = "all"
        self._current_page: int = 0
        self._compact_kpi: bool | None = None
        self._compact_sections: bool | None = None
        self._tile_cols: int = 4
        self._tile_buttons: dict[int, TableTileButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self._scroll)

        body = QWidget()
        body.setObjectName("MainCanvas")
        self._scroll.setWidget(body)

        self._root = QVBoxLayout(body)
        self._root.setContentsMargins(20, 14, 20, 16)
        self._root.setSpacing(12)

        self._build_header()
        self._build_kpi_row()
        self._build_toolbar()
        self._build_content_grid()

        self.apply_snapshot(self._snapshot)
        self._update_responsive_layout(1100)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Tables")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        self._subtitle_lbl = QLabel("Occupancy and observed service activity")
        self._subtitle_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(self._subtitle_lbl)
        header.addLayout(title_col)
        header.addStretch(1)

        self._branch_combo = CleanComboBox()
        self._branch_combo.setMinimumWidth(150)
        self._branch_combo.addItems(["Downtown Branch"])
        header.addWidget(self._branch_combo)

        self._live_pill = StatusPill("● Live", active=True)
        self._live_pill.clicked.connect(self._toggle_live_state)
        header.addWidget(self._live_pill)

        self._time_lbl = QLabel("2:00 PM")
        self._time_lbl.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 13px; font-weight: 600;"
        )
        header.addWidget(self._time_lbl)

        self._root.addLayout(header)

    def _build_kpi_row(self) -> None:
        self._kpi_grid = QGridLayout()
        self._kpi_grid.setHorizontalSpacing(12)
        self._kpi_grid.setVerticalSpacing(12)

        self._kpi_total = KpiCard("Total Tables", "18", "tables", Colors.TEXT_SECONDARY, Colors.BG_CANVAS)
        self._kpi_occupied = KpiCard("Occupied", "10", "people", Colors.TEAL, Colors.TEAL_LIGHT)
        self._kpi_available = KpiCard("Available", "8", "tables", Colors.BLUE, Colors.BLUE_LIGHT)
        self._kpi_attention = KpiCard(
            "Needs Attention",
            "2",
            "warning",
            Colors.AMBER,
            Colors.AMBER_LIGHT,
            delta_text="Included in occupied",
            delta_tone="warning",
        )

        self._kpi_cards = (
            self._kpi_total,
            self._kpi_occupied,
            self._kpi_available,
            self._kpi_attention,
        )
        self._root.addLayout(self._kpi_grid)

    def _build_toolbar(self) -> None:
        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)

        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        self._filter_buttons: dict[str, PillToggleButton] = {}
        for key, label in _FILTERS:
            btn = PillToggleButton(label, variant="chip")
            btn.setChecked(key == "all")
            btn.clicked.connect(lambda _checked=False, k=key: self._on_filter_changed(k))
            self._filter_group.addButton(btn)
            self._filter_buttons[key] = btn
            toolbar.addWidget(btn)

        toolbar.addStretch(1)

        self._view_group = QButtonGroup(self)
        self._view_group.setExclusive(True)
        self._grid_view_btn = PillToggleButton("  Grid", variant="segment")
        self._grid_view_btn.setIcon(make_vector_icon("overview", "#FFFFFF", size=14))
        self._grid_view_btn.setChecked(True)
        self._floor_view_btn = PillToggleButton("  Floor Map", variant="segment")
        self._floor_view_btn.setIcon(make_vector_icon("tables", Colors.TEXT_SECONDARY, size=14))
        self._view_group.addButton(self._grid_view_btn)
        self._view_group.addButton(self._floor_view_btn)
        self._grid_view_btn.clicked.connect(lambda: self._on_view_changed("grid"))
        self._floor_view_btn.clicked.connect(lambda: self._on_view_changed("floor"))
        toolbar.addWidget(self._grid_view_btn)
        toolbar.addWidget(self._floor_view_btn)

        self._root.addLayout(toolbar)

    def _build_content_grid(self) -> None:
        self._content_grid = QGridLayout()
        self._content_grid.setHorizontalSpacing(14)
        self._content_grid.setVerticalSpacing(14)

        # Left 2/3: Grid / Floor Map stacked views
        self._left_card = CardFrame()
        left_layout = QVBoxLayout(self._left_card)
        left_layout.setContentsMargins(16, 14, 16, 14)
        left_layout.setSpacing(10)

        self._view_stack = QStackedWidget()

        grid_page = QWidget()
        grid_page_layout = QVBoxLayout(grid_page)
        grid_page_layout.setContentsMargins(0, 0, 0, 0)
        grid_page_layout.setSpacing(10)

        self._tiles_grid = QGridLayout()
        self._tiles_grid.setHorizontalSpacing(12)
        self._tiles_grid.setVerticalSpacing(12)
        grid_page_layout.addLayout(self._tiles_grid)
        grid_page_layout.addStretch(1)

        pagination_row = QHBoxLayout()
        self._showing_lbl = QLabel("Showing 12 of 18 tables")
        self._showing_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none; background: transparent;"
        )
        pagination_row.addWidget(self._showing_lbl)
        pagination_row.addStretch(1)

        self._prev_btn = QPushButton("‹")
        self._prev_btn.setObjectName("OutlineButton")
        self._prev_btn.setFixedWidth(32)
        self._prev_btn.clicked.connect(lambda: self._change_page(-1))
        pagination_row.addWidget(self._prev_btn)

        self._page_buttons_row = QHBoxLayout()
        self._page_buttons_row.setSpacing(4)
        pagination_row.addLayout(self._page_buttons_row)

        self._next_btn = QPushButton("›")
        self._next_btn.setObjectName("OutlineButton")
        self._next_btn.setFixedWidth(32)
        self._next_btn.clicked.connect(lambda: self._change_page(1))
        pagination_row.addWidget(self._next_btn)

        grid_page_layout.addLayout(pagination_row)
        self._view_stack.addWidget(grid_page)

        floor_page = QWidget()
        floor_page_layout = QVBoxLayout(floor_page)
        floor_page_layout.setContentsMargins(0, 0, 0, 0)
        self._floor_map = LiveFloorMapWidget()
        self._floor_map.table_selected.connect(self._on_table_selected)
        floor_page_layout.addWidget(self._floor_map)
        self._view_stack.addWidget(floor_page)

        left_layout.addWidget(self._view_stack, stretch=1)

        # Right 1/3: Selected table detail + activity timeline
        self._detail_card = CardFrame()
        detail_layout = QVBoxLayout(self._detail_card)
        detail_layout.setContentsMargins(16, 14, 16, 14)
        detail_layout.setSpacing(10)

        top_row = QHBoxLayout()
        self._selected_title_lbl = QLabel("Table 07")
        self._selected_title_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;"
        )
        top_row.addWidget(self._selected_title_lbl)

        self._selected_status_badge = QLabel("Needs Attention")
        top_row.addWidget(self._selected_status_badge)
        top_row.addStretch(1)
        top_row.addWidget(IconBadge("tables", Colors.TEAL, Colors.TEAL_LIGHT, size=32))
        detail_layout.addLayout(top_row)

        self._guests_row_lbl = self._add_detail_row(detail_layout, "people", "4 / 4 seats")
        self._since_row_lbl = self._add_detail_row(detail_layout, "clock", "Occupied since 1:36 PM")
        self._duration_row_lbl = self._add_detail_row(detail_layout, "clock", "Duration 24 min")
        self._service_row_lbl = self._add_detail_row(detail_layout, "service", "Last service visit 8 min ago")
        self._staff_row_lbl = self._add_detail_row(detail_layout, "people", "Last visiting staff Ahmed Hassan")

        view_cam_btn = QPushButton("  View Camera")
        view_cam_btn.setObjectName("OutlineButton")
        view_cam_btn.setIcon(make_vector_icon("live_view", Colors.TEAL_TEXT, size=16))
        view_cam_btn.clicked.connect(lambda: self.navigate_requested.emit("live_view"))
        detail_layout.addWidget(view_cam_btn)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background-color: {Colors.BORDER}; border: none;")
        detail_layout.addWidget(divider)

        activity_title = QLabel("Table Activity")
        activity_title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 14px; font-weight: 700; border: none;"
        )
        detail_layout.addWidget(activity_title)

        self._activity_container = QVBoxLayout()
        self._activity_container.setSpacing(6)
        detail_layout.addLayout(self._activity_container)
        detail_layout.addStretch(1)

        # Bottom: Occupancy Today chart spanning full width
        self._chart_card = CardFrame()
        chart_layout = QHBoxLayout(self._chart_card)
        chart_layout.setContentsMargins(16, 14, 16, 14)
        chart_layout.setSpacing(16)

        chart_col = QVBoxLayout()
        chart_col.setSpacing(6)
        chart_title = QLabel("Occupancy Today")
        chart_title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;"
        )
        chart_col.addWidget(chart_title)
        self._occupancy_chart = SmoothAreaChartWidget(
            y_axis_title="Occupied Tables",
            y_max_override=18.0,
            y_tick_count=6,
            label_stride=1,
        )
        chart_col.addWidget(self._occupancy_chart, stretch=1)
        chart_layout.addLayout(chart_col, stretch=1)

        legend_col = QVBoxLayout()
        legend_col.setSpacing(10)
        legend_col.addStretch(1)
        self._legend_occupied = _OccupancyLegendRow(Colors.TEAL, "Occupied: 10")
        self._legend_available = _OccupancyLegendRow(Colors.BLUE, "Available: 8")
        self._legend_attention = _OccupancyLegendRow(Colors.AMBER_FILL, "Needs attention: 2")
        legend_col.addWidget(self._legend_occupied)
        legend_col.addWidget(self._legend_available)
        legend_col.addWidget(self._legend_attention)
        legend_col.addStretch(1)
        legend_wrap = QWidget()
        legend_wrap.setLayout(legend_col)
        legend_wrap.setFixedWidth(150)
        chart_layout.addWidget(legend_wrap)

        self._content_grid.addWidget(self._left_card, 0, 0, 1, 2)
        self._content_grid.addWidget(self._detail_card, 0, 2, 1, 1)
        self._content_grid.addWidget(self._chart_card, 1, 0, 1, 3)
        self._root.addLayout(self._content_grid)

    def _add_detail_row(self, parent_layout: QVBoxLayout, icon_name: str, text: str) -> QLabel:
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(IconBadge(icon_name, Colors.TEXT_SECONDARY, Colors.BG_CANVAS, size=24))
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; border: none;")
        row.addWidget(lbl, stretch=1)
        parent_layout.addLayout(row)
        return lbl

    # ------------------------------------------------------------------ #
    # Responsive layout
    # ------------------------------------------------------------------ #

    def _update_responsive_layout(self, avail_width: int) -> None:
        compact_kpi = avail_width < 760
        if compact_kpi != self._compact_kpi:
            self._compact_kpi = compact_kpi
            relayout_kpi_grid(self._kpi_grid, self._kpi_cards, compact_kpi)

        compact_sections = avail_width < 820
        if compact_sections != self._compact_sections:
            self._compact_sections = compact_sections
            for widget in (self._left_card, self._detail_card, self._chart_card):
                self._content_grid.removeWidget(widget)

            if compact_sections:
                self._content_grid.setColumnStretch(0, 1)
                self._content_grid.setColumnStretch(1, 0)
                self._content_grid.setColumnStretch(2, 0)
                self._content_grid.addWidget(self._left_card, 0, 0)
                self._content_grid.addWidget(self._detail_card, 1, 0)
                self._content_grid.addWidget(self._chart_card, 2, 0)
            else:
                self._content_grid.setColumnStretch(0, 1)
                self._content_grid.setColumnStretch(1, 1)
                self._content_grid.setColumnStretch(2, 1)
                self._content_grid.addWidget(self._left_card, 0, 0, 1, 2)
                self._content_grid.addWidget(self._detail_card, 0, 2, 1, 1)
                self._content_grid.addWidget(self._chart_card, 1, 0, 1, 3)

        tile_cols = 2 if avail_width < 620 else (3 if avail_width < 900 else 4)
        if tile_cols != self._tile_cols:
            self._tile_cols = tile_cols
            self._rebuild_tile_grid()

    # ------------------------------------------------------------------ #
    # State / interaction
    # ------------------------------------------------------------------ #

    def _on_filter_changed(self, key: str) -> None:
        self._active_filter = key
        self._current_page = 0
        self._rebuild_tile_grid()

    def _on_view_changed(self, mode: str) -> None:
        self._view_stack.setCurrentIndex(0 if mode == "grid" else 1)

    def _change_page(self, delta: int) -> None:
        self._current_page = max(0, self._current_page + delta)
        self._rebuild_tile_grid()

    def _toggle_live_state(self) -> None:
        self._snapshot.is_live = not self._snapshot.is_live
        if self._snapshot.is_live:
            self._live_pill.set_state("● Live", True)
        else:
            self._live_pill.set_state("● Paused", False)

    def _on_table_selected(self, table_id: int) -> None:
        self._selected_table_id = table_id
        self._floor_map.set_selected_table(table_id)
        self._refresh_selected_table_panel()
        self._highlight_selected_tile()
        self.table_selected.emit(table_id)

    def _filtered_tables(self) -> list[TableState]:
        return [t for t in self._snapshot.tables if _matches_filter(t, self._active_filter)]

    def _rebuild_tile_grid(self) -> None:
        while self._tiles_grid.count():
            item = self._tiles_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._tile_buttons.clear()

        filtered = self._filtered_tables()
        total = len(filtered)
        cols = self._tile_cols
        page_count = max(1, math.ceil(total / PAGE_SIZE))
        self._current_page = min(self._current_page, page_count - 1)

        start = self._current_page * PAGE_SIZE
        page_tables = filtered[start : start + PAGE_SIZE]

        for idx, table in enumerate(page_tables):
            tile = TableTileButton(table)
            tile.clicked.connect(self._on_table_selected)
            self._tile_buttons[table.table_id] = tile
            self._tiles_grid.addWidget(tile, idx // cols, idx % cols)

        self._showing_lbl.setText(f"Showing {len(page_tables)} of {total} tables")
        self._rebuild_page_buttons(page_count)
        self._prev_btn.setEnabled(self._current_page > 0)
        self._next_btn.setEnabled(self._current_page < page_count - 1)
        self._highlight_selected_tile()

    def _rebuild_page_buttons(self, page_count: int) -> None:
        while self._page_buttons_row.count():
            item = self._page_buttons_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        for page_idx in range(page_count):
            btn = QPushButton(str(page_idx + 1))
            btn.setFixedSize(26, 26)
            btn.setCheckable(True)
            btn.setChecked(page_idx == self._current_page)
            is_current = page_idx == self._current_page
            bg = Colors.TEAL if is_current else Colors.BG_SURFACE
            fg = "#FFFFFF" if is_current else Colors.TEXT_SECONDARY
            border = Colors.TEAL if is_current else Colors.BORDER
            btn.setStyleSheet(
                f"""
                QPushButton {{
                    background-color: {bg};
                    color: {fg};
                    border: 1px solid {border};
                    border-radius: 7px;
                    font-size: 12px;
                    font-weight: 600;
                }}
                """
            )
            btn.clicked.connect(lambda _checked=False, p=page_idx: self._go_to_page(p))
            self._page_buttons_row.addWidget(btn)

    def _go_to_page(self, page_idx: int) -> None:
        self._current_page = page_idx
        self._rebuild_tile_grid()

    def _highlight_selected_tile(self) -> None:
        for table_id, tile in self._tile_buttons.items():
            table = next((t for t in self._snapshot.tables if t.table_id == table_id), None)
            if table is not None:
                tile.set_selected(table_id == self._selected_table_id, table.status)

    # ------------------------------------------------------------------ #
    # Snapshot binding
    # ------------------------------------------------------------------ #

    def apply_snapshot(self, snapshot: TablesSnapshot) -> None:
        """Bind a new ``TablesSnapshot`` to all Tables page widgets."""
        self._snapshot = snapshot
        self._selected_table_id = snapshot.selected_table_id
        self._current_page = 0

        self._branch_combo.setCurrentText(snapshot.branch_name)
        self._live_pill.set_state("● Live" if snapshot.is_live else "● Paused", snapshot.is_live)
        self._time_lbl.setText(snapshot.current_time_label)

        self._kpi_total.set_value(str(snapshot.total_tables))
        self._kpi_occupied.set_value(str(snapshot.occupied_count))
        self._kpi_available.set_value(str(snapshot.available_count))
        self._kpi_attention.set_value(str(snapshot.needs_attention_count))

        for key, label in _FILTERS:
            counts = {
                "all": snapshot.total_tables,
                "occupied": snapshot.occupied_count,
                "available": snapshot.available_count,
                "needs_attention": snapshot.needs_attention_count,
            }
            self._filter_buttons[key].setText(f"{label} {counts[key]}")

        self._floor_map.set_scene_state(snapshot.tables, [], self._selected_table_id)
        self._rebuild_tile_grid()
        self._refresh_selected_table_panel()

        self._occupancy_chart.set_data(snapshot.occupancy_today, y_max_override=18.0)
        self._legend_occupied.set_text(f"Occupied: {snapshot.occupied_count}")
        self._legend_available.set_text(f"Available: {snapshot.available_count}")
        self._legend_attention.set_text(f"Needs attention: {snapshot.needs_attention_count}")

    def _refresh_selected_table_panel(self) -> None:
        table: TableState | None = next(
            (t for t in self._snapshot.tables if t.table_id == self._selected_table_id),
            self._snapshot.tables[0] if self._snapshot.tables else None,
        )
        if table is None:
            return

        self._selected_title_lbl.setText(f"Table {table.label}")
        if table.status == TableStatus.NEEDS_ATTENTION:
            badge_text, bg, fg = "Needs Attention", Colors.AMBER_LIGHT, Colors.AMBER_TEXT
        elif table.status == TableStatus.OCCUPIED:
            badge_text, bg, fg = "Occupied", Colors.TEAL_LIGHT, Colors.TEAL_TEXT
        else:
            badge_text, bg, fg = "Available", Colors.BG_CANVAS, Colors.TEXT_SECONDARY

        self._selected_status_badge.setText(badge_text)
        self._selected_status_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 6px; "
            "padding: 2px 8px; font-size: 11px; font-weight: 600; border: none;"
        )

        if table.status == TableStatus.AVAILABLE:
            self._guests_row_lbl.setText(f"0 / {table.seats} seats (Empty)")
            self._since_row_lbl.setText("Currently available")
            self._duration_row_lbl.setText("No active occupancy")
            self._service_row_lbl.setText("No active service required")
            self._staff_row_lbl.setText("No recent visiting staff")
        else:
            self._guests_row_lbl.setText(f"{table.guests} / {table.seats} seats")
            since_text = f"Occupied since {table.occupied_since_label}" if table.occupied_since_label else "Occupied"
            self._since_row_lbl.setText(since_text)
            self._duration_row_lbl.setText(f"Duration {table.occupied_minutes} min")
            visit_min = table.last_service_minutes_ago or 0
            self._service_row_lbl.setText(f"Last service visit {visit_min} min ago")
            self._staff_row_lbl.setText(f"Last visiting staff {table.last_staff_name or '—'}")

        self._rebuild_activity_timeline(table.table_id)

    def _rebuild_activity_timeline(self, table_id: int) -> None:
        while self._activity_container.count():
            item = self._activity_container.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        events = self._snapshot.activity_log.get(table_id, [])
        if not events:
            empty = QLabel("No recent activity observed.")
            empty.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
            self._activity_container.addWidget(empty)
            return

        for event in events:
            row = QHBoxLayout()
            row.setSpacing(8)

            dot = QFrame()
            dot.setFixedSize(8, 8)
            dot.setStyleSheet(f"background-color: {Colors.TEAL}; border-radius: 4px; border: none;")
            row.addWidget(dot, alignment=Qt.AlignmentFlag.AlignTop)

            time_lbl = QLabel(event.time_label)
            time_lbl.setFixedWidth(62)
            time_lbl.setStyleSheet(
                f"color: {Colors.TEXT_MUTED}; font-size: 11px; font-weight: 600; border: none;"
            )
            row.addWidget(time_lbl)

            desc_lbl = QLabel(event.description)
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; border: none;")
            row.addWidget(desc_lbl, stretch=1)

            row_widget = QWidget()
            row_widget.setLayout(row)
            self._activity_container.addWidget(row_widget)

    def selected_table_id(self) -> int:
        """Return the currently highlighted table ID."""
        return self._selected_table_id
