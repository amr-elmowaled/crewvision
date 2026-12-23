"""Restaurant Overview page matching the CrewVision Overview UI design."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.data_models import OverviewSnapshot, SampleDataProvider, TableState, TableStatus
from ui.theme import Colors, make_vector_icon
from ui.widgets.cards import (
    AlertRowButton,
    CardFrame,
    CleanComboBox,
    FlowLayout,
    IconBadge,
    KpiCard,
    StatusPill,
    relayout_kpi_grid,
)
from ui.widgets.charts import SmoothAreaChartWidget
from ui.widgets.floor_map_2d import FloorMap2DWidget, MappedCustomer2D, MappedStaff2D, MappedTable2D


class _LegendChip(QWidget):
    """Small color swatch + text label for the Live Floor Map legend."""

    def __init__(
        self,
        label: str,
        color_hex: str,
        outlined: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        swatch = QFrame()
        if outlined:
            swatch.setFixedSize(18, 12)
            swatch.setStyleSheet(
                f"background: transparent; border: 2px solid {color_hex}; border-radius: 4px;"
            )
        else:
            swatch.setFixedSize(11, 11)
            swatch.setStyleSheet(f"background-color: {color_hex}; border-radius: 5px; border: none;")

        self._label = QLabel(label)
        self._label.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 11px; border: none; background: transparent;"
        )
        layout.addWidget(swatch)
        layout.addWidget(self._label)

    def set_text(self, label: str) -> None:
        self._label.setText(label)


class CameraPreviewWidget(QFrame):
    """Clickable Camera 01 preview thumbnail shown inside the Camera Status card."""

    clicked = pyqtSignal()

    def __init__(self, camera_label: str = "Camera 01", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._camera_label = camera_label
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setMinimumSize(170, 112)
        self.setMaximumHeight(140)

    def set_camera_label(self, label: str) -> None:
        self._camera_label = label
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)

        # Warm ambient dining-room camera perspective frame
        grad = QLinearGradient(0.0, 0.0, rect.width(), rect.height())
        grad.setColorAt(0.0, QColor("#334155"))
        grad.setColorAt(0.55, QColor("#475569"))
        grad.setColorAt(1.0, QColor("#1E293B"))
        painter.setPen(QPen(QColor(Colors.BORDER_STRONG), 1.0))
        painter.setBrush(grad)
        painter.drawRoundedRect(rect, 10.0, 10.0)

        # Stylized perspective dining floor + camera-angle table markers
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        for frac in (0.38, 0.58, 0.78):
            y = rect.top() + rect.height() * frac
            painter.drawLine(QPointF(rect.left() + 8.0, y), QPointF(rect.right() - 8.0, y))

        # Mini angled tabletops
        painter.setPen(QPen(QColor("#94A3B8"), 1.0))
        painter.setBrush(QColor("#D6C3A5"))
        for tx, ty, tw, th in (
            (0.14, 0.44, 0.21, 0.16),
            (0.56, 0.39, 0.22, 0.16),
            (0.28, 0.67, 0.23, 0.16),
            (0.64, 0.63, 0.21, 0.15),
        ):
            painter.drawRoundedRect(
                QRectF(rect.width() * tx, rect.height() * ty, rect.width() * tw, rect.height() * th),
                3.0,
                3.0,
            )

        # Top-left live camera badge
        pill_rect = QRectF(10.0, 10.0, 92.0, 22.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 195))
        painter.drawRoundedRect(pill_rect, 11.0, 11.0)
        painter.setBrush(QColor("#22C55E"))
        painter.drawEllipse(QPointF(21.0, 21.0), 3.8, 3.8)
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(28.0, 10.0, 70.0, 22.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._camera_label,
        )

        # Subtle bottom-right stream hint
        painter.setPen(QColor(226, 232, 240, 220))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Medium))
        painter.drawText(
            rect.adjusted(0, 0, -10, -5),
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
            "Open Live View →",
        )
        painter.end()


class OverviewPage(QWidget):
    """Ahmed's Restaurant Overview page combining KPIs, floor map, alerts, and activity."""

    navigate_requested = pyqtSignal(str)
    table_selected = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._snapshot: OverviewSnapshot = SampleDataProvider.get_overview("Today")
        self._selected_table_id: int = self._snapshot.selected_table_id
        self._compact_kpi: bool | None = None
        self._compact_sections: bool | None = None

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
        self._build_content_grid()

        self.apply_snapshot(self._snapshot)
        self._update_responsive_layout(1100)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Restaurant Overview")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        self._subtitle_lbl = QLabel("Downtown Branch")
        self._subtitle_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(self._subtitle_lbl)
        header.addLayout(title_col)
        header.addStretch(1)

        self._live_pill = StatusPill("● Live", active=True)
        self._live_pill.clicked.connect(self._toggle_live_state)
        header.addWidget(self._live_pill)

        self._period_combo = CleanComboBox()
        self._period_combo.setMinimumWidth(115)
        self._period_combo.addItems(["Today", "Yesterday", "This Shift"])
        self._period_combo.currentTextChanged.connect(self._on_period_changed)
        header.addWidget(self._period_combo)

        self._root.addLayout(header)

    def _build_kpi_row(self) -> None:
        self._kpi_grid = QGridLayout()
        self._kpi_grid.setHorizontalSpacing(12)
        self._kpi_grid.setVerticalSpacing(12)

        self._kpi_customers = KpiCard("Customers Now", "38", "people", Colors.TEAL, Colors.TEAL_LIGHT)
        self._kpi_tables = KpiCard("Occupied Tables", "12 / 18", "tables", Colors.TEAL, Colors.TEAL_LIGHT)
        self._kpi_staff = KpiCard("Staff on Floor", "6", "person", Colors.TEAL, Colors.TEAL_LIGHT)
        self._kpi_awaiting = KpiCard(
            "Tables Awaiting Service",
            "2",
            "warning",
            Colors.AMBER,
            Colors.AMBER_LIGHT,
        )

        self._kpi_cards = (
            self._kpi_customers,
            self._kpi_tables,
            self._kpi_staff,
            self._kpi_awaiting,
        )
        self._root.addLayout(self._kpi_grid)

    def _build_content_grid(self) -> None:
        self._content_grid = QGridLayout()
        self._content_grid.setHorizontalSpacing(14)
        self._content_grid.setVerticalSpacing(14)

        # Left 2/3: Live Floor Map card
        self._map_card = CardFrame()
        map_layout = QVBoxLayout(self._map_card)
        map_layout.setContentsMargins(16, 14, 16, 12)
        map_layout.setSpacing(10)

        map_title = QLabel("Live Floor Map")
        map_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;")
        map_layout.addWidget(map_title)

        self._floor_map = FloorMap2DWidget(show_table_icons=True)
        self._floor_map.setMinimumHeight(450)
        self._floor_map.table_selected.connect(self._on_table_selected)
        map_layout.addWidget(self._floor_map, stretch=1)

        legend_row = QHBoxLayout()
        legend_row.setSpacing(10)

        legend_wrap = QWidget()
        legend_flow = FlowLayout(spacing=11, v_spacing=4, parent=legend_wrap)
        legend_flow.addWidget(_LegendChip("Occupied", "#2BB89A"))
        legend_flow.addWidget(_LegendChip("Empty", "#CBD5E1"))
        legend_flow.addWidget(_LegendChip("Needs Attention", Colors.AMBER_FILL))
        self._staff_legend = _LegendChip("Staff (6)", Colors.BLUE)
        legend_flow.addWidget(self._staff_legend)
        legend_flow.addWidget(_LegendChip("Selected", "#14B8A6", outlined=True))
        legend_row.addWidget(legend_wrap, stretch=1)

        self._tables_summary_lbl = QLabel("Tables: 18 | Occupied: 12")
        self._tables_summary_lbl.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 11px; font-weight: 600; border: none;"
        )
        legend_row.addWidget(self._tables_summary_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)
        map_layout.addLayout(legend_row)

        # Right 1/3: Needs Attention + Selected Table cards
        self._right_col_widget = QWidget()
        right_col = QVBoxLayout(self._right_col_widget)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(14)

        alerts_card = CardFrame()
        alerts_layout = QVBoxLayout(alerts_card)
        alerts_layout.setContentsMargins(16, 14, 16, 14)
        alerts_layout.setSpacing(8)

        alerts_title = QLabel("Needs Attention")
        alerts_title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;"
        )
        alerts_layout.addWidget(alerts_title)

        self._alerts_container = QVBoxLayout()
        self._alerts_container.setSpacing(7)
        alerts_layout.addLayout(self._alerts_container)
        right_col.addWidget(alerts_card)

        table_card = CardFrame()
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(16, 14, 16, 14)
        table_layout.setSpacing(10)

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
        table_layout.addLayout(top_row)

        self._guests_row_lbl = self._add_detail_row(table_layout, "people", "4 guests")
        self._duration_row_lbl = self._add_detail_row(table_layout, "clock", "Occupied for 24 min")
        self._service_row_lbl = self._add_detail_row(table_layout, "service", "Last service visit 8 min ago")

        view_cam_btn = QPushButton("  View Camera")
        view_cam_btn.setObjectName("OutlineButton")
        view_cam_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        view_cam_btn.setIcon(make_vector_icon("live_view", Colors.TEAL_TEXT, size=16))
        view_cam_btn.clicked.connect(lambda: self.navigate_requested.emit("live_view"))
        table_layout.addWidget(view_cam_btn)

        right_col.addWidget(table_card, stretch=1)

        # Bottom-left 2/3: Customer Activity chart
        self._activity_card = CardFrame()
        activity_layout = QVBoxLayout(self._activity_card)
        activity_layout.setContentsMargins(16, 14, 16, 12)
        activity_layout.setSpacing(6)

        activity_title = QLabel("Customer Activity")
        activity_title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;"
        )
        activity_layout.addWidget(activity_title)

        self._activity_chart = SmoothAreaChartWidget(
            y_axis_title="Customers",
            y_max_override=50.0,
            y_tick_count=5,
            label_stride=1,
        )
        activity_layout.addWidget(self._activity_chart, stretch=1)

        # Bottom-right 1/3: Camera Status card
        self._cam_card = CardFrame()
        cam_layout = QVBoxLayout(self._cam_card)
        cam_layout.setContentsMargins(16, 14, 16, 14)
        cam_layout.setSpacing(10)

        cam_title = QLabel("Camera Status")
        cam_title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;"
        )
        cam_layout.addWidget(cam_title)

        cam_body = QHBoxLayout()
        cam_body.setSpacing(12)

        status_col = QVBoxLayout()
        status_col.setSpacing(10)
        self._online_lbl = self._make_camera_status_box(status_col, Colors.TEAL_LIGHT, Colors.TEAL_TEXT, "3 Online")
        self._offline_lbl = self._make_camera_status_box(status_col, Colors.RED_SOFT, Colors.RED_TEXT, "1 Offline")
        status_col.addStretch(1)
        cam_body.addLayout(status_col, stretch=1)

        self._cam_preview = CameraPreviewWidget("Camera 01")
        self._cam_preview.clicked.connect(lambda: self.navigate_requested.emit("live_view"))
        cam_body.addWidget(self._cam_preview, stretch=2)

        cam_layout.addLayout(cam_body, stretch=1)
        self._root.addLayout(self._content_grid)

    def _update_responsive_layout(self, avail_width: int) -> None:
        compact_kpi = avail_width < 760
        if compact_kpi != self._compact_kpi:
            self._compact_kpi = compact_kpi
            relayout_kpi_grid(self._kpi_grid, self._kpi_cards, compact_kpi)

        compact_sections = avail_width < 820
        if compact_sections != self._compact_sections:
            self._compact_sections = compact_sections
            for widget in (
                self._map_card,
                self._right_col_widget,
                self._activity_card,
                self._cam_card,
            ):
                self._content_grid.removeWidget(widget)

            if compact_sections:
                self._content_grid.setColumnStretch(0, 1)
                self._content_grid.setColumnStretch(1, 0)
                self._content_grid.setColumnStretch(2, 0)
                self._content_grid.addWidget(self._map_card, 0, 0)
                self._content_grid.addWidget(self._right_col_widget, 1, 0)
                self._content_grid.addWidget(self._activity_card, 2, 0)
                self._content_grid.addWidget(self._cam_card, 3, 0)
            else:
                self._content_grid.setColumnStretch(0, 4)
                self._content_grid.setColumnStretch(1, 4)
                self._content_grid.setColumnStretch(2, 3)
                self._content_grid.setRowStretch(0, 3)
                self._content_grid.setRowStretch(1, 1)
                self._content_grid.addWidget(self._map_card, 0, 0, 1, 2)
                self._content_grid.addWidget(self._right_col_widget, 0, 2, 1, 1)
                self._content_grid.addWidget(self._activity_card, 1, 0, 1, 2)
                self._content_grid.addWidget(self._cam_card, 1, 2, 1, 1)

    def _add_detail_row(self, parent_layout: QVBoxLayout, icon_name: str, text: str) -> QLabel:
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(IconBadge(icon_name, Colors.TEXT_SECONDARY, Colors.BG_CANVAS, size=24))
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; border: none;")
        row.addWidget(lbl, stretch=1)
        parent_layout.addLayout(row)
        return lbl

    def _make_camera_status_box(
        self,
        parent_layout: QVBoxLayout,
        bg_hex: str,
        fg_hex: str,
        text: str,
    ) -> QLabel:
        box = QFrame()
        box.setStyleSheet(
            f"background-color: {bg_hex}; border: 1px solid {Colors.BORDER}; border-radius: 10px;"
        )
        box_layout = QHBoxLayout(box)
        box_layout.setContentsMargins(10, 8, 10, 8)
        box_layout.setSpacing(8)
        box_layout.addWidget(IconBadge("live_view", fg_hex, bg_hex, size=24))
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color: {fg_hex}; font-size: 12px; font-weight: 700; border: none;")
        box_layout.addWidget(lbl, stretch=1)
        parent_layout.addWidget(box)
        return lbl

    def _on_period_changed(self, period: str) -> None:
        self.apply_snapshot(SampleDataProvider.get_overview(period))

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
        self.table_selected.emit(table_id)

    def update_2d_floor_entities(
        self,
        tables: list[MappedTable2D],
        staff: list[MappedStaff2D],
        width_m: float,
        height_m: float,
        customers: list[MappedCustomer2D] | None = None,
    ) -> None:
        """Update the calibrated 2D floor map (identical to SettingsPage, with dining table icons)."""
        self._floor_map.update_mapped_entities(tables, staff, width_m, height_m, customers=customers)

    def apply_snapshot(self, snapshot: OverviewSnapshot) -> None:
        """Bind a new ``OverviewSnapshot`` to all Overview widgets."""
        self._snapshot = snapshot
        self._selected_table_id = snapshot.selected_table_id

        self._subtitle_lbl.setText(snapshot.branch_name)
        self._live_pill.set_state("● Live" if snapshot.is_live else "● Paused", snapshot.is_live)

        self._kpi_customers.set_value(str(snapshot.customers_now))
        self._kpi_tables.set_value(f"{snapshot.occupied_tables} / {snapshot.total_tables}")
        self._kpi_staff.set_value(str(snapshot.staff_on_floor))
        self._kpi_awaiting.set_value(str(snapshot.awaiting_service_count))

        self._floor_map.set_table_statuses({t.table_id: t.status.value for t in snapshot.tables})
        self._floor_map.set_selected_table(self._selected_table_id)
        self._staff_legend.set_text(f"Staff ({snapshot.staff_on_floor})")
        self._tables_summary_lbl.setText(
            f"Tables: {snapshot.total_tables} | Occupied: {snapshot.occupied_tables}"
        )

        self._rebuild_alerts(snapshot)
        self._refresh_selected_table_panel()

        self._activity_chart.set_data(snapshot.customer_activity, y_max_override=50.0)
        self._online_lbl.setText(f"{snapshot.cameras_online} Online")
        self._offline_lbl.setText(f"{snapshot.cameras_offline} Offline")
        self._cam_preview.set_camera_label(snapshot.active_camera_label)

    def _rebuild_alerts(self, snapshot: OverviewSnapshot) -> None:
        while self._alerts_container.count():
            item = self._alerts_container.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not snapshot.alerts:
            empty = QLabel("All monitored tables and cameras are healthy.")
            empty.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
            self._alerts_container.addWidget(empty)
            return

        for alert in snapshot.alerts:
            icon_name = "live_view" if alert.target_type == "camera" else "warning"
            row = AlertRowButton(alert.severity, alert.title, alert.description, icon_name)
            if alert.target_type == "table":
                row.clicked.connect(lambda tid=alert.target_id: self._on_table_selected(tid))
            else:
                row.clicked.connect(lambda: self.navigate_requested.emit("live_view"))
            self._alerts_container.addWidget(row)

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
            self._guests_row_lbl.setText(f"0 / {table.seats} guests (Empty)")
            self._duration_row_lbl.setText("Currently available")
            self._service_row_lbl.setText("No active service required")
        else:
            self._guests_row_lbl.setText(f"{table.guests} guests")
            self._duration_row_lbl.setText(f"Occupied for {table.occupied_minutes} min")
            if table.last_service_minutes_ago is None:
                self._service_row_lbl.setText("Last service visit —")
            else:
                self._service_row_lbl.setText(f"Last service visit {table.last_service_minutes_ago} min ago")

    def selected_table_id(self) -> int:
        """Return the currently highlighted table ID."""
        return self._selected_table_id
