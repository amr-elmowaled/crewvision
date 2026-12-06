"""Analytics page matching the CrewVision Analytics UI mockup and Semester 1 KPIs."""

from __future__ import annotations

import csv
from pathlib import Path

from PyQt6.QtCore import Qt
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
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.data_models import AnalyticsSnapshot, SampleDataProvider, TimeSeriesPoint
from ui.theme import Colors, make_vector_icon
from ui.widgets.cards import CardFrame, CleanComboBox, IconBadge, KpiCard, relayout_kpi_grid
from ui.widgets.charts import (
    HorizontalBarChartWidget,
    SmoothAreaChartWidget,
    VerticalBarChartWidget,
)
from ui.widgets.heatmap import MovementHeatmapWidget


class _SubTabButton(QPushButton):
    """Sub-navigation tab button with green bottom underline when active."""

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


def _style_table(table: QTableWidget) -> None:
    """Apply clean SaaS table styling aligned with CrewVision cards."""
    table.setAlternatingRowColors(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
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
            text-align: left;
        }}
        QTableWidget::item {{
            padding: 10px 12px;
            border-bottom: 1px solid {Colors.BORDER};
        }}
        QTableWidget::item:selected {{
            background: {Colors.TEAL_LIGHT};
            color: {Colors.TEXT_PRIMARY};
        }}
        """
    )


class AnalyticsPage(QWidget):
    """Ahmed's Analytics interface with Overview, Customers, Tables, and Staff sub-tabs."""

    SUBTABS: list[tuple[str, str]] = [
        ("overview", "Overview"),
        ("customers", "Customers"),
        ("tables", "Tables"),
        ("staff", "Staff"),
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._snapshot: AnalyticsSnapshot = SampleDataProvider.get_analytics("Nov 21 – Nov 27, 2026")
        self._active_subtab = "overview"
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

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Analytics")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub = QLabel("Understand activity across your restaurant")
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col)
        header.addStretch(1)

        # Single-venue indicator badge (Semester 1 single-camera prototype scope)
        branch_pill = QFrame()
        branch_pill.setStyleSheet(
            f"background-color: {Colors.BG_SURFACE}; border: 1px solid {Colors.BORDER}; border-radius: 8px;"
        )
        bp_layout = QHBoxLayout(branch_pill)
        bp_layout.setContentsMargins(10, 5, 12, 5)
        bp_layout.setSpacing(6)
        bp_layout.addWidget(IconBadge("overview", Colors.TEXT_SECONDARY, Colors.BG_SURFACE, size=18))
        self._branch_lbl = QLabel("Downtown Branch")
        self._branch_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 500; border: none;"
        )
        bp_layout.addWidget(self._branch_lbl)
        header.addWidget(branch_pill)

        self._range_combo = CleanComboBox()
        self._range_combo.setMinimumWidth(195)
        self._range_combo.addItems(["Nov 21 – Nov 27, 2026", "Today (Dec 6, 2026)", "Last 30 Days"])
        self._range_combo.currentTextChanged.connect(self._on_range_changed)
        header.addWidget(self._range_combo)

        export_btn = QPushButton("  Export Report")
        export_btn.setObjectName("OutlineButton")
        export_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        export_btn.setIcon(make_vector_icon("export", Colors.TEAL_TEXT, size=16))
        export_btn.clicked.connect(self._on_export_clicked)
        header.addWidget(export_btn)

        self._root.addLayout(header)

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
        self._subtab_indices: dict[str, int] = {}

        # Tab 0: Overview (2x2 charts grid matching mockup)
        overview_tab = QWidget()
        self._ov_grid = QGridLayout(overview_tab)
        self._ov_grid.setContentsMargins(0, 0, 0, 0)
        self._ov_grid.setHorizontalSpacing(14)
        self._ov_grid.setVerticalSpacing(14)

        # Top-left: Customer Visits & Peak Hours
        self._peak_card, peak_layout = self._make_chart_card(
            "Customer Visits & Peak Hours",
            "Visits by hour · selected week",
        )
        self._peak_chart = SmoothAreaChartWidget(y_max_override=300.0, y_tick_count=6)
        peak_layout.addWidget(self._peak_chart, stretch=1)

        # Top-right: Occupancy by Day
        self._occ_card, occ_layout = self._make_chart_card("Occupancy by Day")
        self._occ_chart = VerticalBarChartWidget(unit_suffix="%", max_value=100.0)
        occ_layout.addWidget(self._occ_chart, stretch=1)

        # Bottom-left: Movement Heatmap
        self._heat_card, heat_layout = self._make_chart_card(
            "Movement Heatmap",
            "Relative movement density · selected week",
        )
        self._heatmap = MovementHeatmapWidget()
        heat_layout.addWidget(self._heatmap, stretch=1)

        # Bottom-right: Staff Activity
        self._staff_card, staff_layout = self._make_chart_card(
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

        cust_chart_card, cust_chart_layout = self._make_chart_card(
            "Hourly Customer Traffic Breakdown",
            "Unique customer visits tracked per time window",
        )
        self._cust_detail_chart = SmoothAreaChartWidget(y_axis_title="Visits", y_max_override=300.0, y_tick_count=6)
        cust_chart_layout.addWidget(self._cust_detail_chart)
        cust_layout.addWidget(cust_chart_card)

        cust_table_card, cust_table_layout = self._make_chart_card("Peak Window Summary")
        self._cust_table = QTableWidget(0, 3)
        self._cust_table.setHorizontalHeaderLabels(["Time Window", "Observed Visits", "Share of Total"])
        _style_table(self._cust_table)
        cust_table_layout.addWidget(self._cust_table)
        cust_layout.addWidget(cust_table_card)
        self._subtab_indices["customers"] = self._subtab_stack.addWidget(cust_tab)

        # Tab 2: Tables detail view
        tables_tab = QWidget()
        tables_layout = QVBoxLayout(tables_tab)
        tables_layout.setContentsMargins(0, 0, 0, 0)
        tables_layout.setSpacing(14)

        tbl_chart_card, tbl_chart_layout = self._make_chart_card("Daily Table Occupancy Rate")
        self._tbl_detail_chart = VerticalBarChartWidget(unit_suffix="%", max_value=100.0)
        tbl_chart_layout.addWidget(self._tbl_detail_chart)
        tables_layout.addWidget(tbl_chart_card)

        tbl_list_card, tbl_list_layout = self._make_chart_card(
            "Table Stay Duration & Occupancy Breakdown",
            "Top utilized tables in the selected period",
        )
        self._tables_table = QTableWidget(0, 4)
        self._tables_table.setHorizontalHeaderLabels(
            ["Table", "Occupancy Rate", "Avg Stay Duration", "Completed Turns"]
        )
        _style_table(self._tables_table)
        tbl_list_layout.addWidget(self._tables_table)
        tables_layout.addWidget(tbl_list_card)
        self._subtab_indices["tables"] = self._subtab_stack.addWidget(tables_tab)

        # Tab 3: Staff detail view
        staff_tab = QWidget()
        staff_tab_layout = QVBoxLayout(staff_tab)
        staff_tab_layout.setContentsMargins(0, 0, 0, 0)
        staff_tab_layout.setSpacing(14)

        st_chart_card, st_chart_layout = self._make_chart_card(
            "Service Visits by Staff Member",
            "Observed table visits during selected period",
        )
        self._staff_detail_chart = HorizontalBarChartWidget()
        st_chart_layout.addWidget(self._staff_detail_chart)
        staff_tab_layout.addWidget(st_chart_card)

        st_list_card, st_list_layout = self._make_chart_card(
            "Staff Movement, Idle Time & Table Assignment",
            "Semester 1 KPI metrics summary",
        )
        self._staff_table = QTableWidget(0, 5)
        self._staff_table.setHorizontalHeaderLabels(
            ["Staff ID", "Name", "Service Visits", "Active / Idle Time", "Assigned Tables"]
        )
        _style_table(self._staff_table)
        st_list_layout.addWidget(self._staff_table)
        staff_tab_layout.addWidget(st_list_card)
        self._subtab_indices["staff"] = self._subtab_stack.addWidget(staff_tab)

        self._root.addWidget(self._subtab_stack, stretch=1)

    def _update_responsive_layout(self, avail_width: int) -> None:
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

    def _make_chart_card(self, title: str, subtitle: str | None = None) -> tuple[CardFrame, QVBoxLayout]:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;")
        layout.addWidget(t_lbl)

        if subtitle:
            s_lbl = QLabel(subtitle)
            s_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
            layout.addWidget(s_lbl)

        return card, layout

    def _build_footer_banner(self) -> None:
        banner = QFrame()
        banner.setObjectName("FooterBanner")
        layout = QHBoxLayout(banner)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(12)

        layout.addWidget(IconBadge("calendar", Colors.TEAL, Colors.TEAL_LIGHT, size=24))
        self._peak_footer_lbl = QLabel("Peak activity: Friday, 7–9 PM")
        self._peak_footer_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-weight: 600; border: none;"
        )
        layout.addWidget(self._peak_footer_lbl)

        sep = QFrame()
        sep.setFixedSize(1, 16)
        sep.setStyleSheet(f"background-color: {Colors.TEAL_BORDER}; border: none;")
        layout.addWidget(sep)

        layout.addWidget(IconBadge("tables", Colors.TEAL, Colors.TEAL_LIGHT, size=24))
        self._most_occ_footer_lbl = QLabel("Most occupied: Table 08 · 86%")
        self._most_occ_footer_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-weight: 600; border: none;"
        )
        layout.addWidget(self._most_occ_footer_lbl)

        layout.addStretch(1)

        self._updated_footer_lbl = QLabel("Sample data · Updated 2 min ago")
        self._updated_footer_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; border: none;"
        )
        layout.addWidget(self._updated_footer_lbl)

        self._root.addWidget(banner)

    def _on_range_changed(self, date_range: str) -> None:
        self.apply_snapshot(SampleDataProvider.get_analytics(date_range))

    def set_subtab(self, key: str) -> None:
        """Switch active Analytics sub-tab (overview, customers, tables, staff)."""
        if key not in self._subtab_indices:
            return
        self._active_subtab = key
        for btn_key, btn in self._subtab_buttons.items():
            btn.set_active(btn_key == key)
        self._subtab_stack.setCurrentIndex(self._subtab_indices[key])

    def active_subtab(self) -> str:
        """Return currently active sub-tab key."""
        return self._active_subtab

    def apply_snapshot(self, snapshot: AnalyticsSnapshot) -> None:
        """Populate all Analytics KPI cards, charts, heatmap, tables, and footer."""
        self._snapshot = snapshot

        self._branch_lbl.setText(snapshot.branch_name)
        self._kpi_visits.set_value(f"{snapshot.customer_visits:,}")
        self._kpi_visits.set_delta(snapshot.customer_visits_delta, "positive", "vs previous week")

        self._kpi_occupancy.set_value(f"{snapshot.avg_occupancy_pct}%")
        self._kpi_occupancy.set_delta(snapshot.avg_occupancy_delta, "positive")

        self._kpi_avg_time.set_value(f"{snapshot.avg_table_time_min} min")
        self._kpi_avg_time.set_delta(snapshot.avg_table_time_delta, "warning")

        self._kpi_service.set_value(f"{snapshot.service_visits:,}")
        self._kpi_service.set_delta(snapshot.service_visits_delta, "positive")

        max_hourly = max((p.value for p in snapshot.hourly_visits), default=100.0)
        y_cap = 300.0 if max_hourly <= 280 else None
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

    def _populate_detail_tables(self, snapshot: AnalyticsSnapshot) -> None:
        # Customers table
        total_hourly = sum(p.value for p in snapshot.hourly_visits) or 1.0
        self._cust_table.setRowCount(len(snapshot.hourly_visits))
        for r, pt in enumerate(snapshot.hourly_visits):
            pct = (pt.value / total_hourly) * 100.0
            self._cust_table.setItem(r, 0, QTableWidgetItem(pt.label))
            self._cust_table.setItem(r, 1, QTableWidgetItem(str(int(round(pt.value)))))
            self._cust_table.setItem(r, 2, QTableWidgetItem(f"{pct:.1f}%"))

        # Tables breakdown
        self._tables_table.setRowCount(len(snapshot.table_breakdown))
        for r, row in enumerate(snapshot.table_breakdown):
            self._tables_table.setItem(r, 0, QTableWidgetItem(row.label))
            self._tables_table.setItem(r, 1, QTableWidgetItem(f"{row.occupancy_pct}%"))
            self._tables_table.setItem(r, 2, QTableWidgetItem(f"{row.avg_stay_min} min"))
            self._tables_table.setItem(r, 3, QTableWidgetItem(str(row.turns_count)))

        # Staff breakdown
        self._staff_table.setRowCount(len(snapshot.staff_activity))
        for r, row in enumerate(snapshot.staff_activity):
            self._staff_table.setItem(r, 0, QTableWidgetItem(row.staff_id))
            self._staff_table.setItem(r, 1, QTableWidgetItem(row.name))
            self._staff_table.setItem(r, 2, QTableWidgetItem(str(row.service_visits)))
            self._staff_table.setItem(
                r, 3, QTableWidgetItem(f"{row.active_minutes}m active / {row.idle_minutes}m idle")
            )
            self._staff_table.setItem(r, 4, QTableWidgetItem(row.assigned_tables))

    def export_to_csv(self, file_path: Path) -> Path:
        """Write current Analytics metrics and breakdowns to a CSV file."""
        snap = self._snapshot
        with file_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["CrewVision Analytics Report", snap.branch_name, snap.date_range])
            writer.writerow([])
            writer.writerow(["KPI", "Value", "Change"])
            writer.writerow(["Customer Visits", snap.customer_visits, snap.customer_visits_delta])
            writer.writerow(["Average Occupancy", f"{snap.avg_occupancy_pct}%", snap.avg_occupancy_delta])
            writer.writerow(["Avg. Time at Table", f"{snap.avg_table_time_min} min", snap.avg_table_time_delta])
            writer.writerow(["Service Visits", snap.service_visits, snap.service_visits_delta])
            writer.writerow([])
            writer.writerow(["Hour", "Visits"])
            for pt in snap.hourly_visits:
                writer.writerow([pt.label, int(round(pt.value))])
            writer.writerow([])
            writer.writerow(["Day", "Occupancy %"])
            for pt in snap.occupancy_by_day:
                writer.writerow([pt.label, int(round(pt.value))])
            writer.writerow([])
            writer.writerow(["Staff ID", "Name", "Service Visits", "Active Min", "Idle Min", "Assigned Tables"])
            for row in snap.staff_activity:
                writer.writerow(
                    [row.staff_id, row.name, row.service_visits, row.active_minutes, row.idle_minutes, row.assigned_tables]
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
