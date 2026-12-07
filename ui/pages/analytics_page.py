"""Analytics page matching the CrewVision Analytics UI mockup and Semester 1 KPIs."""

from __future__ import annotations

import csv
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.data_models import AnalyticsSnapshot, SampleDataProvider, TimeSeriesPoint
from ui.theme import Colors, make_vector_icon
from ui.widgets.cards import CardFrame, CleanComboBox, FlowLayout, IconBadge, KpiCard, relayout_kpi_grid
from ui.widgets.charts import (
    HorizontalBarChartWidget,
    SmoothAreaChartWidget,
    VerticalBarChartWidget,
)
from ui.widgets.heatmap import MovementHeatmapWidget


class _SubTabButton(QPushButton):
    """Sub-navigation tab button with teal bottom underline when active."""

    def __init__(self, key: str, label: str, parent: QWidget | None = None) -> None:
        super().__init__(label, parent)
        self.tab_key = key
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFlat(True)
        self.set_active(False)

    def set_active(self, active: bool) -> None:
        if active:
            self.setStyleSheet(
                f"""
                QPushButton {{
                    background: transparent;
                    border: none;
                    border-bottom: 2.5px solid {Colors.TEAL};
                    color: {Colors.TEXT_PRIMARY};
                    padding: 8px 6px;
                    font-size: 13px;
                    font-weight: 700;
                }}
                """
            )
        else:
            self.setStyleSheet(
                f"""
                QPushButton {{
                    background: transparent;
                    border: none;
                    border-bottom: 2.5px solid transparent;
                    color: {Colors.TEXT_MUTED};
                    padding: 8px 6px;
                    font-size: 13px;
                    font-weight: 500;
                }}
                QPushButton:hover {{
                    color: {Colors.TEXT_PRIMARY};
                }}
                """
            )


class _SummaryMetricChip(QFrame):
    """Compact inline KPI chip used at the top of detail sub-tabs."""

    def __init__(self, label: str, value: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            f"background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 8px;"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 7, 12, 7)
        layout.setSpacing(6)

        lbl = QLabel(label)
        lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; font-weight: 500; border: none;")
        layout.addWidget(lbl)

        self._val_lbl = QLabel(value)
        self._val_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-weight: 700; border: none;")
        layout.addWidget(self._val_lbl)

    def set_value(self, value: str) -> None:
        self._val_lbl.setText(value)
        self._val_lbl.adjustSize()
        self.adjustSize()
        self.updateGeometry()
        parent = self.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().invalidate()
            parent.layout().activate()
            parent.updateGeometry()


def _style_table(table: QTableWidget) -> None:
    """Apply clean SaaS table styling aligned with CrewVision cards."""
    table.setAlternatingRowColors(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(40)
    table.setShowGrid(False)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    header = table.horizontalHeader()
    header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    header.setHighlightSections(False)

    table.setStyleSheet(
        f"""
        QTableWidget {{
            background: {Colors.BG_SURFACE};
            border: none;
            font-size: 13px;
            color: {Colors.TEXT_PRIMARY};
        }}
        QHeaderView::section {{
            background: {Colors.BG_SUBTLE};
            color: {Colors.TEXT_MUTED};
            font-size: 12px;
            font-weight: 600;
            border: none;
            border-bottom: 1px solid {Colors.BORDER};
            padding: 10px 12px;
        }}
        QTableWidget::item {{
            padding: 8px 12px;
            border-bottom: 1px solid {Colors.BORDER};
        }}
        QTableWidget::item:selected {{
            background: {Colors.TEAL_LIGHT};
            color: {Colors.TEXT_PRIMARY};
        }}
        """
    )


def _fit_table_height(table: QTableWidget) -> None:
    """Resize ``table`` height to fit all rows cleanly without nested scrollbars."""
    header_h = max(36, table.horizontalHeader().sizeHint().height())
    rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
    table.setFixedHeight(max(120, header_h + rows_h + 6))


def _format_duration_minutes(total_minutes: int) -> str:
    """Format minutes cleanly as '5h 42m' for longer spans or '48m' for short spans."""
    if total_minutes >= 120:
        hours, mins = divmod(total_minutes, 60)
        return f"{hours}h {mins:02d}m" if mins else f"{hours}h"
    return f"{total_minutes}m"


class AnalyticsPage(QWidget):
    """Ahmed's Analytics interface with Overview, Customers, Tables, and Staff sub-tabs."""

    navigate_requested = pyqtSignal(str)

    SUBTABS: list[tuple[str, str]] = [
        ("overview", "Overview"),
        ("customers", "Customers"),
        ("tables", "Tables"),
        ("staff", "Staff"),
    ]

    DATE_RANGES: tuple[str, ...] = (
        "Nov 21 – Nov 27, 2026",
        "Today (Dec 7, 2026)",
        "Last 30 Days",
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._snapshot: AnalyticsSnapshot = SampleDataProvider.get_analytics(self.DATE_RANGES[0])
        self._active_subtab = "overview"
        self._compact_header: bool | None = None
        self._compact_kpi: bool | None = None
        self._compact_charts: bool | None = None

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
        self._build_subtab_bar()
        self._build_kpi_row()
        self._build_subtab_stack()
        self._build_footer_banner()

        self.apply_snapshot(self._snapshot)
        self.set_subtab("overview")
        self._update_responsive_layout(1100)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def _build_header(self) -> None:
        self._header_grid = QGridLayout()
        self._header_grid.setContentsMargins(0, 0, 0, 0)
        self._header_grid.setHorizontalSpacing(12)
        self._header_grid.setVerticalSpacing(8)

        self._title_widget = QWidget()
        title_col = QVBoxLayout(self._title_widget)
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        title = QLabel("Analytics")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub = QLabel("Understand activity across your restaurant")
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(sub)

        self._controls_widget = QWidget()
        controls_layout = QHBoxLayout(self._controls_widget)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(10)

        # Single-venue indicator badge (Semester 1 single-camera prototype scope)
        branch_pill = QFrame()
        branch_pill.setStyleSheet(
            f"background-color: {Colors.BG_SURFACE}; border: 1px solid {Colors.BORDER}; border-radius: 8px;"
        )
        bp_layout = QHBoxLayout(branch_pill)
        bp_layout.setContentsMargins(10, 5, 12, 5)
        bp_layout.setSpacing(6)
        bp_layout.addWidget(IconBadge("location", Colors.TEXT_SECONDARY, Colors.BG_SURFACE, size=18))
        self._branch_lbl = QLabel("Downtown Branch")
        self._branch_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 500; border: none;"
        )
        bp_layout.addWidget(self._branch_lbl)
        controls_layout.addWidget(branch_pill)

        # Calendar icon + CleanComboBox date-range selector matching mockup
        range_frame = QFrame()
        range_frame.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SURFACE}; border: 1px solid {Colors.BORDER}; border-radius: 8px; }}"
            f"QFrame:hover {{ border-color: {Colors.BORDER_STRONG}; }}"
        )
        range_layout = QHBoxLayout(range_frame)
        range_layout.setContentsMargins(10, 2, 4, 2)
        range_layout.setSpacing(4)
        range_layout.addWidget(IconBadge("calendar", Colors.TEXT_SECONDARY, Colors.BG_SURFACE, size=18))

        self._range_combo = CleanComboBox()
        self._range_combo.setMinimumWidth(168)
        self._range_combo.setStyleSheet(
            f"""
            QComboBox {{
                background: transparent;
                border: none;
                padding: 4px 24px 4px 4px;
                color: {Colors.TEXT_PRIMARY};
                font-size: 13px;
                font-weight: 500;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
            """
        )
        self._range_combo.addItems(list(self.DATE_RANGES))
        self._range_combo.currentTextChanged.connect(self._on_range_changed)
        range_layout.addWidget(self._range_combo)
        controls_layout.addWidget(range_frame)

        export_btn = QPushButton("  Export Report")
        export_btn.setObjectName("OutlineButton")
        export_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        export_btn.setIcon(make_vector_icon("export", Colors.TEAL_TEXT, size=16))
        export_btn.clicked.connect(self._on_export_clicked)
        controls_layout.addWidget(export_btn)

        self._root.addLayout(self._header_grid)

    def _build_subtab_bar(self) -> None:
        bar_wrap = QFrame()
        bar_wrap.setStyleSheet(
            f"border: none; border-bottom: 1px solid {Colors.BORDER}; background: transparent;"
        )
        bar_layout = QHBoxLayout(bar_wrap)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        bar_layout.setSpacing(22)

        self._subtab_buttons: dict[str, _SubTabButton] = {}
        for key, label in self.SUBTABS:
            btn = _SubTabButton(key, label)
            btn.clicked.connect(lambda _checked=False, k=key: self.set_subtab(k))
            self._subtab_buttons[key] = btn
            bar_layout.addWidget(btn)
        bar_layout.addStretch(1)

        self._root.addWidget(bar_wrap)

    def _build_kpi_row(self) -> None:
        self._kpi_grid = QGridLayout()
        self._kpi_grid.setHorizontalSpacing(12)
        self._kpi_grid.setVerticalSpacing(12)

        self._kpi_visits = KpiCard(
            "Customer Visits",
            "1,248",
            "people",
            Colors.TEAL,
            Colors.TEAL_LIGHT,
            delta_text="+12.4%",
            delta_suffix="vs previous week",
        )
        self._kpi_occupancy = KpiCard(
            "Average Occupancy",
            "68%",
            "tables",
            Colors.BLUE,
            Colors.BLUE_LIGHT,
            delta_text="+5.2 pts",
        )
        self._kpi_avg_time = KpiCard(
            "Avg. Time at Table",
            "47 min",
            "clock",
            Colors.AMBER,
            Colors.AMBER_LIGHT,
            delta_text="-3 min",
            delta_tone="warning",
        )
        self._kpi_service = KpiCard(
            "Service Visits",
            "864",
            "service",
            Colors.BLUE,
            Colors.BLUE_LIGHT,
            delta_text="+8.1%",
        )

        self._kpi_cards = (
            self._kpi_visits,
            self._kpi_occupancy,
            self._kpi_avg_time,
            self._kpi_service,
        )
        self._root.addLayout(self._kpi_grid)

    def _build_subtab_stack(self) -> None:
        self._subtab_stack = QStackedWidget()
        self._subtab_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._subtab_indices: dict[str, int] = {}

        # Tab 0: Overview (2x2 charts grid matching mockup)
        overview_tab = QWidget()
        self._ov_grid = QGridLayout(overview_tab)
        self._ov_grid.setContentsMargins(0, 0, 0, 0)
        self._ov_grid.setHorizontalSpacing(14)
        self._ov_grid.setVerticalSpacing(14)
        self._ov_grid.setRowStretch(0, 1)
        self._ov_grid.setRowStretch(1, 1)

        # Top-left: Customer Visits & Peak Hours
        self._peak_card, peak_layout, self._peak_sub_lbl = self._make_chart_card(
            "Customer Visits & Peak Hours",
            "Visits by hour · selected week",
        )
        self._peak_chart = SmoothAreaChartWidget(y_max_override=300.0, y_tick_count=6)
        peak_layout.addWidget(self._peak_chart, stretch=1)

        # Top-right: Occupancy by Day
        self._occ_card, occ_layout, _ = self._make_chart_card("Occupancy by Day")
        self._occ_chart = VerticalBarChartWidget(unit_suffix="%", max_value=100.0)
        occ_layout.addWidget(self._occ_chart, stretch=1)

        # Bottom-left: Movement Heatmap
        self._heat_card, heat_layout, self._heat_sub_lbl = self._make_chart_card(
            "Movement Heatmap",
            "Relative movement density · selected week",
        )
        self._heatmap = MovementHeatmapWidget()
        heat_layout.addWidget(self._heatmap, stretch=1)

        # Bottom-right: Staff Activity
        self._staff_card, staff_layout, self._staff_sub_lbl = self._make_chart_card(
            "Staff Activity",
            "Observed service visits · selected week",
        )
        self._staff_chart = HorizontalBarChartWidget()
        staff_layout.addWidget(self._staff_chart, stretch=1)
        disclaimer = QLabel("Activity counts do not measure service quality.")
        disclaimer.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; font-style: italic; border: none;"
        )
        staff_layout.addWidget(disclaimer)

        self._subtab_indices["overview"] = self._subtab_stack.addWidget(overview_tab)

        # Tab 1: Customers detail view
        cust_tab = QWidget()
        cust_layout = QVBoxLayout(cust_tab)
        cust_layout.setContentsMargins(0, 0, 0, 0)
        cust_layout.setSpacing(14)

        cust_summary = QWidget()
        cust_flow = FlowLayout(spacing=10, v_spacing=8, parent=cust_summary)
        self._cust_peak_chip = _SummaryMetricChip("Peak Window:", "8 PM (260 visits)")
        self._cust_avg_chip = _SummaryMetricChip("Avg. per Window:", "133 visits")
        self._cust_total_chip = _SummaryMetricChip("Tracked Visits:", "1,248")
        cust_flow.addWidget(self._cust_peak_chip)
        cust_flow.addWidget(self._cust_avg_chip)
        cust_flow.addWidget(self._cust_total_chip)
        cust_layout.addWidget(cust_summary)

        cust_chart_card, cust_chart_layout, self._cust_chart_sub_lbl = self._make_chart_card(
            "Hourly Customer Traffic Breakdown",
            "Unique customer visits tracked per time window · selected week",
        )
        self._cust_detail_chart = SmoothAreaChartWidget(
            y_axis_title="Visits",
            y_max_override=300.0,
            y_tick_count=6,
        )
        self._cust_detail_chart.setMinimumHeight(210)
        cust_chart_layout.addWidget(self._cust_detail_chart)
        cust_layout.addWidget(cust_chart_card)

        cust_table_card, cust_table_layout, _ = self._make_chart_card(
            "Peak Window Summary",
            "Customer volume distribution across operating hours",
        )
        self._cust_table = QTableWidget(0, 4)
        self._cust_table.setHorizontalHeaderLabels(
            ["Time Window", "Observed Visits", "Share of Total", "Activity Level"]
        )
        _style_table(self._cust_table)
        cust_table_layout.addWidget(self._cust_table)
        cust_layout.addWidget(cust_table_card)
        cust_layout.addStretch(1)
        self._subtab_indices["customers"] = self._subtab_stack.addWidget(cust_tab)

        # Tab 2: Tables detail view
        tables_tab = QWidget()
        tables_layout = QVBoxLayout(tables_tab)
        tables_layout.setContentsMargins(0, 0, 0, 0)
        tables_layout.setSpacing(14)

        tbl_top_row = QHBoxLayout()
        tbl_top_row.setSpacing(10)
        tbl_summary = QWidget()
        tbl_flow = FlowLayout(spacing=10, v_spacing=8, parent=tbl_summary)
        self._tbl_top_chip = _SummaryMetricChip("Most Utilized:", "Table 08 (86%)")
        self._tbl_stay_chip = _SummaryMetricChip("Avg. Stay:", "47 min")
        self._tbl_turns_chip = _SummaryMetricChip("Total Turns (Top 6):", "210")
        tbl_flow.addWidget(self._tbl_top_chip)
        tbl_flow.addWidget(self._tbl_stay_chip)
        tbl_flow.addWidget(self._tbl_turns_chip)
        tbl_top_row.addWidget(tbl_summary, stretch=1)

        open_tables_btn = QPushButton("Open Tables View →")
        open_tables_btn.setObjectName("OutlineButton")
        open_tables_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        open_tables_btn.clicked.connect(lambda: self.navigate_requested.emit("tables"))
        tbl_top_row.addWidget(open_tables_btn)
        tables_layout.addLayout(tbl_top_row)

        tbl_chart_card, tbl_chart_layout, self._tbl_chart_sub_lbl = self._make_chart_card(
            "Daily Table Occupancy Rate",
            "Average dining floor occupancy by day · selected week",
        )
        self._tbl_detail_chart = VerticalBarChartWidget(unit_suffix="%", max_value=100.0)
        self._tbl_detail_chart.setMinimumHeight(200)
        tbl_chart_layout.addWidget(self._tbl_detail_chart)
        tables_layout.addWidget(tbl_chart_card)

        tbl_list_card, tbl_list_layout, _ = self._make_chart_card(
            "Table Stay Duration & Occupancy Breakdown",
            "Top utilized tables in the selected period",
        )
        self._tables_table = QTableWidget(0, 4)
        self._tables_table.setHorizontalHeaderLabels(
            ["Table", "Occupancy Rate", "Avg. Stay Duration", "Completed Turns"]
        )
        _style_table(self._tables_table)
        tbl_list_layout.addWidget(self._tables_table)
        tables_layout.addWidget(tbl_list_card)
        tables_layout.addStretch(1)
        self._subtab_indices["tables"] = self._subtab_stack.addWidget(tables_tab)

        # Tab 3: Staff detail view
        staff_tab = QWidget()
        staff_tab_layout = QVBoxLayout(staff_tab)
        staff_tab_layout.setContentsMargins(0, 0, 0, 0)
        staff_tab_layout.setSpacing(14)

        staff_summary = QWidget()
        staff_flow = FlowLayout(spacing=10, v_spacing=8, parent=staff_summary)
        self._staff_active_chip = _SummaryMetricChip("Avg. Active Ratio:", "85%")
        self._staff_visits_chip = _SummaryMetricChip("Observed Visits:", "864")
        self._staff_dist_chip = _SummaryMetricChip("Total Floor Movement:", "63.1 km")
        staff_flow.addWidget(self._staff_active_chip)
        staff_flow.addWidget(self._staff_visits_chip)
        staff_flow.addWidget(self._staff_dist_chip)
        staff_tab_layout.addWidget(staff_summary)

        st_chart_card, st_chart_layout, self._staff_chart_sub_lbl = self._make_chart_card(
            "Service Visits by Staff Member",
            "Observed table visits · selected week",
        )
        self._staff_detail_chart = HorizontalBarChartWidget()
        self._staff_detail_chart.setMinimumHeight(195)
        st_chart_layout.addWidget(self._staff_detail_chart)
        st_disclaimer = QLabel("Activity counts do not measure service quality.")
        st_disclaimer.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; font-style: italic; border: none;"
        )
        st_chart_layout.addWidget(st_disclaimer)
        staff_tab_layout.addWidget(st_chart_card)

        st_list_card, st_list_layout, _ = self._make_chart_card(
            "Staff Movement, Attendance & Table Assignment",
            "Semester 1 KPI metrics summary (movement, idle time, service visits, attendance, assignment)",
        )
        self._staff_table = QTableWidget(0, 7)
        self._staff_table.setHorizontalHeaderLabels(
            [
                "Staff ID",
                "Name",
                "Attendance",
                "Service Visits",
                "Active / Idle Time",
                "Distance",
                "Assigned Tables",
            ]
        )
        _style_table(self._staff_table)
        st_header = self._staff_table.horizontalHeader()
        st_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        st_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        st_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        st_header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        st_list_layout.addWidget(self._staff_table)
        staff_tab_layout.addWidget(st_list_card)
        staff_tab_layout.addStretch(1)
        self._subtab_indices["staff"] = self._subtab_stack.addWidget(staff_tab)

        self._root.addWidget(self._subtab_stack, stretch=1)

    def _build_footer_banner(self) -> None:
        self._footer_banner = QFrame()
        self._footer_banner.setObjectName("FooterBanner")
        layout = QHBoxLayout(self._footer_banner)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(12)

        self._footer_insights_wrap = QWidget()
        self._footer_insights_wrap.setStyleSheet("background: transparent; border: none;")
        insights_flow = FlowLayout(spacing=12, v_spacing=6, parent=self._footer_insights_wrap)

        self._peak_group = QWidget()
        self._peak_group.setStyleSheet("background: transparent; border: none;")
        pg_layout = QHBoxLayout(self._peak_group)
        pg_layout.setContentsMargins(0, 0, 0, 0)
        pg_layout.setSpacing(8)
        pg_layout.addWidget(IconBadge("calendar", Colors.TEAL, Colors.TEAL_LIGHT, size=24))
        self._peak_footer_lbl = QLabel("Peak activity: Friday, 7–9 PM")
        self._peak_footer_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-weight: 600; border: none;"
        )
        pg_layout.addWidget(self._peak_footer_lbl)
        insights_flow.addWidget(self._peak_group)

        sep = QFrame()
        sep.setFixedSize(1, 18)
        sep.setStyleSheet(f"background-color: {Colors.TEAL_BORDER}; border: none;")
        insights_flow.addWidget(sep)

        self._occ_group = QWidget()
        self._occ_group.setStyleSheet("background: transparent; border: none;")
        og_layout = QHBoxLayout(self._occ_group)
        og_layout.setContentsMargins(0, 0, 0, 0)
        og_layout.setSpacing(8)
        og_layout.addWidget(IconBadge("tables", Colors.TEAL, Colors.TEAL_LIGHT, size=24))
        self._most_occ_footer_lbl = QLabel("Most occupied: Table 08 · 86%")
        self._most_occ_footer_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-weight: 600; border: none;"
        )
        og_layout.addWidget(self._most_occ_footer_lbl)
        insights_flow.addWidget(self._occ_group)

        layout.addWidget(self._footer_insights_wrap, stretch=1)

        self._updated_footer_lbl = QLabel("Sample data · Updated 2 min ago")
        self._updated_footer_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; border: none;"
        )
        layout.addWidget(self._updated_footer_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._root.addWidget(self._footer_banner)

    def _make_chart_card(
        self,
        title: str,
        subtitle: str | None = None,
    ) -> tuple[CardFrame, QVBoxLayout, QLabel | None]:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;")
        layout.addWidget(t_lbl)

        s_lbl: QLabel | None = None
        if subtitle is not None:
            s_lbl = QLabel(subtitle)
            s_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
            layout.addWidget(s_lbl)

        return card, layout, s_lbl

    # ------------------------------------------------------------------ #
    # Responsive layout
    # ------------------------------------------------------------------ #

    def _update_responsive_layout(self, avail_width: int) -> None:
        compact_header = avail_width < 880
        if compact_header != self._compact_header:
            self._compact_header = compact_header
            self._header_grid.removeWidget(self._title_widget)
            self._header_grid.removeWidget(self._controls_widget)
            if compact_header:
                self._header_grid.setColumnStretch(0, 1)
                self._header_grid.setColumnStretch(1, 0)
                self._header_grid.addWidget(self._title_widget, 0, 0)
                self._header_grid.addWidget(
                    self._controls_widget,
                    1,
                    0,
                    alignment=Qt.AlignmentFlag.AlignLeft,
                )
            else:
                self._header_grid.setColumnStretch(0, 1)
                self._header_grid.setColumnStretch(1, 0)
                self._header_grid.addWidget(self._title_widget, 0, 0)
                self._header_grid.addWidget(
                    self._controls_widget,
                    0,
                    1,
                    alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                )

        compact_kpi = avail_width < 780
        if compact_kpi != self._compact_kpi:
            self._compact_kpi = compact_kpi
            relayout_kpi_grid(self._kpi_grid, self._kpi_cards, compact_kpi)

        compact_charts = avail_width < 820
        if compact_charts != self._compact_charts:
            self._compact_charts = compact_charts
            cards = (self._peak_card, self._occ_card, self._heat_card, self._staff_card)
            for card in cards:
                self._ov_grid.removeWidget(card)
            if compact_charts:
                self._ov_grid.setColumnStretch(0, 1)
                self._ov_grid.setColumnStretch(1, 0)
                for row, card in enumerate(cards):
                    self._ov_grid.addWidget(card, row, 0)
            else:
                self._ov_grid.setColumnStretch(0, 6)
                self._ov_grid.setColumnStretch(1, 4)
                self._ov_grid.addWidget(self._peak_card, 0, 0)
                self._ov_grid.addWidget(self._occ_card, 0, 1)
                self._ov_grid.addWidget(self._heat_card, 1, 0)
                self._ov_grid.addWidget(self._staff_card, 1, 1)

    # ------------------------------------------------------------------ #
    # State / interaction
    # ------------------------------------------------------------------ #

    def _on_range_changed(self, date_range: str) -> None:
        self.apply_snapshot(SampleDataProvider.get_analytics(date_range))

    def set_subtab(self, key: str) -> None:
        """Switch active Analytics sub-tab (overview, customers, tables, staff)."""
        if key not in self._subtab_indices:
            return
        self._active_subtab = key
        for btn_key, btn in self._subtab_buttons.items():
            btn.set_active(btn_key == key)
        active_idx = self._subtab_indices[key]
        self._subtab_stack.setCurrentIndex(active_idx)
        # Prevent tall detail sub-tabs from inflating the Overview tab's minimum height
        for idx in range(self._subtab_stack.count()):
            page = self._subtab_stack.widget(idx)
            if page is not None:
                if idx == active_idx:
                    page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                else:
                    page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._subtab_stack.updateGeometry()
        self._scroll.verticalScrollBar().setValue(0)

    def active_subtab(self) -> str:
        """Return currently active sub-tab key."""
        return self._active_subtab

    def apply_snapshot(self, snapshot: AnalyticsSnapshot) -> None:
        """Populate all Analytics KPI cards, charts, heatmap, tables, and footer."""
        self._snapshot = snapshot
        period = snapshot.period_caption

        self._branch_lbl.setText(snapshot.branch_name)
        self._kpi_visits.set_value(f"{snapshot.customer_visits:,}")
        self._kpi_visits.set_delta(snapshot.customer_visits_delta, "positive", snapshot.comparison_label)

        self._kpi_occupancy.set_value(f"{snapshot.avg_occupancy_pct}%")
        self._kpi_occupancy.set_delta(snapshot.avg_occupancy_delta, "positive")

        self._kpi_avg_time.set_value(f"{snapshot.avg_table_time_min} min")
        self._kpi_avg_time.set_delta(snapshot.avg_table_time_delta, "warning")

        self._kpi_service.set_value(f"{snapshot.service_visits:,}")
        self._kpi_service.set_delta(snapshot.service_visits_delta, "positive")

        # Update dynamic period subtitles
        if self._peak_sub_lbl is not None:
            self._peak_sub_lbl.setText(f"Visits by hour · {period}")
        if self._heat_sub_lbl is not None:
            self._heat_sub_lbl.setText(f"Relative movement density · {period}")
        if self._staff_sub_lbl is not None:
            self._staff_sub_lbl.setText(f"Observed service visits · {period}")
        if self._cust_chart_sub_lbl is not None:
            self._cust_chart_sub_lbl.setText(f"Unique customer visits tracked per time window · {period}")
        if self._tbl_chart_sub_lbl is not None:
            self._tbl_chart_sub_lbl.setText(f"Average dining floor occupancy by day · {period}")
        if self._staff_chart_sub_lbl is not None:
            self._staff_chart_sub_lbl.setText(f"Observed table visits · {period}")

        # Keep mockup's 0..300 Y-axis for weekly counts while auto-scaling Today / Last 30 Days
        max_hourly = max((p.value for p in snapshot.hourly_visits), default=100.0)
        y_cap = 300.0 if 120.0 <= max_hourly <= 280.0 else None
        self._peak_chart.set_data(snapshot.hourly_visits, y_max_override=y_cap)
        self._cust_detail_chart.set_data(snapshot.hourly_visits, y_max_override=y_cap)

        self._occ_chart.set_data(snapshot.occupancy_by_day, max_value=100.0)
        self._tbl_detail_chart.set_data(snapshot.occupancy_by_day, max_value=100.0)

        self._heatmap.set_points(snapshot.heatmap_points)

        staff_points = [TimeSeriesPoint(r.name, float(r.service_visits)) for r in snapshot.staff_activity]
        self._staff_chart.set_data(staff_points)
        self._staff_detail_chart.set_data(staff_points)

        self._populate_detail_tables(snapshot)

        self._peak_footer_lbl.setText(snapshot.peak_activity_summary)
        self._most_occ_footer_lbl.setText(snapshot.most_occupied_summary)
        self._updated_footer_lbl.setText(snapshot.updated_label)
        self._peak_group.adjustSize()
        self._occ_group.adjustSize()
        if self._footer_insights_wrap.layout() is not None:
            self._footer_insights_wrap.layout().invalidate()
            self._footer_insights_wrap.layout().activate()
        self._footer_insights_wrap.updateGeometry()

    def _populate_detail_tables(self, snapshot: AnalyticsSnapshot) -> None:
        # Customers summary chips & table
        total_hourly = sum(p.value for p in snapshot.hourly_visits) or 1.0
        peak_pt = max(snapshot.hourly_visits, key=lambda p: p.value, default=TimeSeriesPoint("—", 0.0))
        avg_win = total_hourly / max(1, len(snapshot.hourly_visits))
        self._cust_peak_chip.set_value(f"{peak_pt.label} ({int(round(peak_pt.value)):,} visits)")
        self._cust_avg_chip.set_value(f"{int(round(avg_win)):,} visits")
        self._cust_total_chip.set_value(f"{snapshot.customer_visits:,}")

        peak_val = max(1.0, peak_pt.value)
        self._cust_table.setRowCount(len(snapshot.hourly_visits))
        for r, pt in enumerate(snapshot.hourly_visits):
            pct = (pt.value / total_hourly) * 100.0
            ratio = pt.value / peak_val
            tier = "Peak" if ratio >= 0.85 else ("High" if ratio >= 0.60 else ("Moderate" if ratio >= 0.35 else "Quiet"))
            self._cust_table.setItem(r, 0, QTableWidgetItem(pt.label))
            self._cust_table.setItem(r, 1, QTableWidgetItem(f"{int(round(pt.value)):,}"))
            self._cust_table.setItem(r, 2, QTableWidgetItem(f"{pct:.1f}%"))
            self._cust_table.setItem(r, 3, QTableWidgetItem(tier))
        _fit_table_height(self._cust_table)

        # Tables summary chips & breakdown
        if snapshot.table_breakdown:
            top_tbl = max(snapshot.table_breakdown, key=lambda t: t.occupancy_pct)
            total_turns = sum(t.turns_count for t in snapshot.table_breakdown)
            self._tbl_top_chip.set_value(f"{top_tbl.label} ({top_tbl.occupancy_pct}%)")
            self._tbl_turns_chip.set_value(f"{total_turns:,}")
        self._tbl_stay_chip.set_value(f"{snapshot.avg_table_time_min} min")

        self._tables_table.setRowCount(len(snapshot.table_breakdown))
        for r, row in enumerate(snapshot.table_breakdown):
            self._tables_table.setItem(r, 0, QTableWidgetItem(row.label))
            self._tables_table.setItem(r, 1, QTableWidgetItem(f"{row.occupancy_pct}%"))
            self._tables_table.setItem(r, 2, QTableWidgetItem(f"{row.avg_stay_min} min"))
            self._tables_table.setItem(r, 3, QTableWidgetItem(f"{row.turns_count:,}"))
        _fit_table_height(self._tables_table)

        # Staff summary chips & breakdown
        total_active = sum(s.active_minutes for s in snapshot.staff_activity)
        total_idle = sum(s.idle_minutes for s in snapshot.staff_activity)
        active_ratio = int(round((total_active / max(1, total_active + total_idle)) * 100.0))
        total_dist_km = sum(s.distance_meters for s in snapshot.staff_activity) / 1000.0
        self._staff_active_chip.set_value(f"{active_ratio}%")
        self._staff_visits_chip.set_value(f"{snapshot.service_visits:,}")
        self._staff_dist_chip.set_value(f"{total_dist_km:.1f} km")

        self._staff_table.setRowCount(len(snapshot.staff_activity))
        for r, row in enumerate(snapshot.staff_activity):
            active_txt = _format_duration_minutes(row.active_minutes)
            idle_txt = _format_duration_minutes(row.idle_minutes)
            dist_txt = f"{row.distance_meters / 1000.0:.2f} km" if row.distance_meters >= 1000 else f"{row.distance_meters} m"
            self._staff_table.setItem(r, 0, QTableWidgetItem(row.staff_id))
            self._staff_table.setItem(r, 1, QTableWidgetItem(row.name))
            self._staff_table.setItem(r, 2, QTableWidgetItem(row.attendance_status))
            self._staff_table.setItem(r, 3, QTableWidgetItem(f"{row.service_visits:,}"))
            self._staff_table.setItem(r, 4, QTableWidgetItem(f"{active_txt} / {idle_txt} ({row.active_pct}%)"))
            self._staff_table.setItem(r, 5, QTableWidgetItem(dist_txt))
            self._staff_table.setItem(r, 6, QTableWidgetItem(row.assigned_tables))
        _fit_table_height(self._staff_table)

    # ------------------------------------------------------------------ #
    # CSV export
    # ------------------------------------------------------------------ #

    def export_to_csv(self, file_path: Path) -> Path:
        """Write current Analytics metrics, trends, and breakdowns to a CSV file."""
        snap = self._snapshot
        with file_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["CrewVision Analytics Report", snap.branch_name, snap.date_range])
            writer.writerow([])
            writer.writerow(["KPI", "Value", "Change", "Comparison"])
            writer.writerow(["Customer Visits", snap.customer_visits, snap.customer_visits_delta, snap.comparison_label])
            writer.writerow(["Average Occupancy", f"{snap.avg_occupancy_pct}%", snap.avg_occupancy_delta, ""])
            writer.writerow(["Avg. Time at Table", f"{snap.avg_table_time_min} min", snap.avg_table_time_delta, ""])
            writer.writerow(["Service Visits", snap.service_visits, snap.service_visits_delta, ""])
            writer.writerow([])
            writer.writerow(["Hour", "Visits"])
            for pt in snap.hourly_visits:
                writer.writerow([pt.label, int(round(pt.value))])
            writer.writerow([])
            writer.writerow(["Day", "Occupancy %"])
            for pt in snap.occupancy_by_day:
                writer.writerow([pt.label, int(round(pt.value))])
            writer.writerow([])
            writer.writerow(["Table", "Occupancy %", "Avg Stay Min", "Completed Turns"])
            for row in snap.table_breakdown:
                writer.writerow([row.label, row.occupancy_pct, row.avg_stay_min, row.turns_count])
            writer.writerow([])
            writer.writerow(
                [
                    "Staff ID",
                    "Name",
                    "Attendance",
                    "Shift Hours",
                    "Service Visits",
                    "Active Min",
                    "Idle Min",
                    "Active %",
                    "Distance (m)",
                    "Assigned Tables",
                ]
            )
            for row in snap.staff_activity:
                writer.writerow(
                    [
                        row.staff_id,
                        row.name,
                        row.attendance_status,
                        row.shift_hours,
                        row.service_visits,
                        row.active_minutes,
                        row.idle_minutes,
                        row.active_pct,
                        row.distance_meters,
                        row.assigned_tables,
                    ]
                )
        return file_path

    def _on_export_clicked(self) -> None:
        default_name = "crewvision_analytics_report.csv"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export CrewVision Analytics Report",
            default_name,
            "CSV Files (*.csv)",
        )
        if not dest:
            return
        self.export_to_csv(Path(dest))
        QMessageBox.information(
            self,
            "Export Complete",
            f"Analytics report exported to:\n{dest}",
        )
