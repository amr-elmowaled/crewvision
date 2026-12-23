"""Staff analytics & monitoring page matching the CrewVision Staff UI mockup."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ui.data_models import SampleDataProvider, StaffMemberDetail, StaffSnapshot
from ui.theme import Colors, make_vector_icon
from ui.widgets.cards import CardFrame, CleanComboBox, IconBadge, KpiCard, relayout_kpi_grid
from ui.widgets.timeline import ActivityTimelineWidget


class _AvatarCircle(QWidget):
    """Circular badge displaying staff initials."""

    def __init__(
        self,
        initials: str,
        bg_hex: str = Colors.TEAL,
        size: int = 30,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._initials = initials
        self._color = QColor(bg_hex)
        self.setFixedSize(size, size)

    def set_avatar(self, initials: str, bg_hex: str) -> None:
        self._initials = initials
        self._color = QColor(bg_hex)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(0.0, 0.0, self.width(), self.height()))
        painter.setPen(QColor("#FFFFFF"))
        font_pt = max(8, int(self.width() * 0.34))
        painter.setFont(QFont("Segoe UI", font_pt, QFont.Weight.Bold))
        painter.drawText(QRectF(0.0, 0.0, self.width(), self.height()), Qt.AlignmentFlag.AlignCenter, self._initials)
        painter.end()


class _AddStaffDialog(QDialog):
    """Lightweight modal dialog for registering a new staff member in the UI."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Staff Member")
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Tariq Mansour")
        self.role_combo = QComboBox()
        self.role_combo.addItems(["Waiter", "Host", "Supervisor"])
        self.zone_combo = QComboBox()
        self.zone_combo.addItems(["Main Hall", "Terrace", "Entrance", "Service Counter"])

        form.addRow("Full Name:", self.name_edit)
        form.addRow("Role:", self.role_combo)
        form.addRow("Initial Zone:", self.zone_combo)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class StaffPage(QWidget):
    """Abdullah's Staff page with KPIs, searchable roster, profile card, timeline, and zone coverage slot."""

    navigate_requested = pyqtSignal(str)
    view_live_position_requested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._snapshot: StaffSnapshot = SampleDataProvider.get_staff("Today")
        self._selected_staff_id: str = self._snapshot.selected_staff_id
        self._filtered_members: list[StaffMemberDetail] = []
        self._visits_sort_desc: bool = True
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
        self._build_middle_row()
        self._build_bottom_row()

        self.apply_snapshot(self._snapshot)
        self._update_responsive_layout(1100)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_responsive_layout(event.size().width())

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Staff")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub = QLabel("Team activity and floor coverage")
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col)
        header.addStretch(1)

        branch_pill = QFrame()
        branch_pill.setStyleSheet(
            f"background-color: {Colors.BG_SURFACE}; border: 1px solid {Colors.BORDER}; border-radius: 8px;"
        )
        bp_layout = QHBoxLayout(branch_pill)
        bp_layout.setContentsMargins(8, 5, 10, 5)
        bp_layout.setSpacing(6)
        bp_layout.addWidget(IconBadge("overview", Colors.TEXT_SECONDARY, Colors.BG_SURFACE, size=18))
        self._branch_lbl = QLabel("Downtown Branch")
        self._branch_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-weight: 500; border: none;"
        )
        bp_layout.addWidget(self._branch_lbl)
        self._branch_pill = branch_pill
        header.addWidget(branch_pill)

        self._period_combo = CleanComboBox()
        self._period_combo.setMinimumWidth(98)
        self._period_combo.addItems(["Today", "Yesterday", "This Shift"])
        self._period_combo.currentTextChanged.connect(self._on_period_changed)
        header.addWidget(self._period_combo)

        add_btn = QPushButton(" Add Staff")
        add_btn.setObjectName("PrimaryButton")
        add_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        add_btn.setIcon(make_vector_icon("plus", "#FFFFFF", size=14))
        add_btn.clicked.connect(self._on_add_staff_clicked)
        header.addWidget(add_btn)

        self._root.addLayout(header)

    def _build_kpi_row(self) -> None:
        self._kpi_grid = QGridLayout()
        self._kpi_grid.setHorizontalSpacing(12)
        self._kpi_grid.setVerticalSpacing(12)

        self._kpi_registered = KpiCard("Registered Staff", "8", "people", Colors.BLUE, Colors.BLUE_LIGHT)
        self._kpi_on_floor = KpiCard("On Floor Now", "6", "walking", Colors.TEAL, Colors.TEAL_LIGHT)
        self._kpi_visits = KpiCard("Service Visits Today", "142", "service", Colors.BLUE, Colors.BLUE_LIGHT)
        self._kpi_zones = KpiCard("Assigned Zones", "3", "layers", Colors.AMBER, Colors.AMBER_LIGHT)

        self._kpi_cards = (
            self._kpi_registered,
            self._kpi_on_floor,
            self._kpi_visits,
            self._kpi_zones,
        )
        self._root.addLayout(self._kpi_grid)

    def _build_middle_row(self) -> None:
        self._mid_grid = QGridLayout()
        self._mid_grid.setHorizontalSpacing(14)
        self._mid_grid.setVerticalSpacing(14)

        self._table_card = CardFrame()
        t_layout = QVBoxLayout(self._table_card)
        t_layout.setContentsMargins(16, 14, 16, 14)
        t_layout.setSpacing(12)

        search_row = QHBoxLayout()
        search_box = QFrame()
        search_box.setStyleSheet(
            f"background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 8px;"
        )
        sb_layout = QHBoxLayout(search_box)
        sb_layout.setContentsMargins(10, 4, 10, 4)
        sb_layout.setSpacing(6)
        sb_layout.addWidget(IconBadge("search", Colors.TEXT_MUTED, Colors.BG_SUBTLE, size=18))

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Search staff by name or ID...")
        self._search_edit.setStyleSheet("border: none; background: transparent; padding: 3px 2px; font-size: 13px;")
        self._search_edit.textChanged.connect(self._refresh_table)
        sb_layout.addWidget(self._search_edit, stretch=1)
        search_row.addWidget(search_box, stretch=1)
        search_row.addStretch(1)
        t_layout.addLayout(search_row)

        self._staff_table = QTableWidget(0, 5)
        self._staff_table.setHorizontalHeaderLabels(["Staff", "Role", "Current Zone", "Service Visits ▼", "Status"])
        self._staff_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._staff_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._staff_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._staff_table.verticalHeader().setVisible(False)
        self._staff_table.setShowGrid(False)
        self._staff_table.setMinimumWidth(0)
        self._staff_table.setMinimumHeight(255)
        hdr = self._staff_table.horizontalHeader()
        hdr.setMinimumSectionSize(52)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self._staff_table.setColumnWidth(4, 148)
        hdr.sectionClicked.connect(self._on_header_clicked)
        self._staff_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self._staff_table.setStyleSheet(
            f"""
            QTableWidget {{
                background: {Colors.BG_SURFACE};
                border: none;
                font-size: 13px;
                color: {Colors.TEXT_PRIMARY};
                outline: none;
            }}
            QHeaderView::section {{
                background: {Colors.BG_SURFACE};
                color: {Colors.TEXT_MUTED};
                font-size: 12px;
                font-weight: 600;
                border: none;
                border-bottom: 1px solid {Colors.BORDER};
                padding: 8px 10px;
                text-align: left;
            }}
            QTableWidget::item {{
                padding: 8px 10px;
                border-bottom: 1px solid {Colors.BORDER};
            }}
            QTableWidget::item:selected {{
                background: {Colors.TEAL_LIGHT};
                color: {Colors.TEXT_PRIMARY};
            }}
            """
        )
        t_layout.addWidget(self._staff_table, stretch=1)

        self._profile_card = CardFrame()
        p_layout = QVBoxLayout(self._profile_card)
        p_layout.setContentsMargins(18, 16, 18, 16)
        p_layout.setSpacing(12)

        top_profile = QHBoxLayout()
        top_profile.setSpacing(12)
        self._profile_avatar = _AvatarCircle("AH", Colors.TEAL, size=52)
        top_profile.addWidget(self._profile_avatar, alignment=Qt.AlignmentFlag.AlignTop)

        id_col = QVBoxLayout()
        id_col.setSpacing(3)
        self._profile_name_lbl = QLabel("Ahmed Hassan")
        self._profile_name_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 17px; font-weight: 700; border: none;"
        )
        self._profile_id_lbl = QLabel("Staff ID: ST-001")
        self._profile_id_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")

        badges_row = QHBoxLayout()
        badges_row.setSpacing(8)
        self._profile_role_badge = QLabel("Waiter")
        self._profile_status_badge = QLabel("● On floor")
        badges_row.addWidget(self._profile_role_badge)
        badges_row.addWidget(self._profile_status_badge)
        badges_row.addStretch(1)

        id_col.addWidget(self._profile_name_lbl)
        id_col.addWidget(self._profile_id_lbl)
        id_col.addLayout(badges_row)
        top_profile.addLayout(id_col, stretch=1)
        p_layout.addLayout(top_profile)

        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background-color: {Colors.BORDER}; border: none;")
        p_layout.addWidget(divider)

        self._zone_val_lbl = self._add_profile_metric_row(p_layout, "location", "Current Zone")
        self._first_obs_val_lbl = self._add_profile_metric_row(p_layout, "clock", "First Observed")
        self._visits_val_lbl = self._add_profile_metric_row(p_layout, "service", "Service Visits Today")
        self._tables_val_lbl = self._add_profile_metric_row(p_layout, "tables", "Tables Visited")
        p_layout.addStretch(1)

        live_pos_btn = QPushButton("  View Live Position")
        live_pos_btn.setObjectName("PrimaryButton")
        live_pos_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        live_pos_btn.setIcon(make_vector_icon("location", "#FFFFFF", size=15))
        live_pos_btn.clicked.connect(self._on_view_live_position)
        p_layout.addWidget(live_pos_btn)

        self._root.addLayout(self._mid_grid)

    def _build_bottom_row(self) -> None:
        self._bot_grid = QGridLayout()
        self._bot_grid.setHorizontalSpacing(14)
        self._bot_grid.setVerticalSpacing(14)

        self._timeline_card = CardFrame()
        tl_layout = QVBoxLayout(self._timeline_card)
        tl_layout.setContentsMargins(16, 14, 16, 14)
        tl_layout.setSpacing(8)

        tl_header = QHBoxLayout()
        tl_titles = QVBoxLayout()
        tl_titles.setSpacing(2)
        tl_title = QLabel("Activity Timeline")
        tl_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;")
        self._tl_sub_lbl = QLabel("Observed presence by zone (10 AM - 4 PM)")
        self._tl_sub_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        tl_titles.addWidget(tl_title)
        tl_titles.addWidget(self._tl_sub_lbl)
        tl_header.addLayout(tl_titles)
        tl_header.addStretch(1)

        dot = QFrame()
        dot.setFixedSize(12, 8)
        dot.setStyleSheet(f"background-color: {Colors.TEAL}; border-radius: 4px; border: none;")
        dot_lbl = QLabel("Observed presence")
        dot_lbl.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 11px; border: none;")
        tl_header.addWidget(dot)
        tl_header.addWidget(dot_lbl)
        tl_layout.addLayout(tl_header)

        self._timeline_widget = ActivityTimelineWidget()
        tl_layout.addWidget(self._timeline_widget, stretch=1)

        # Zone Coverage: intentionally empty slot reserved for 2D floor mapping integration
        self._coverage_card = CardFrame()
        cov_layout = QVBoxLayout(self._coverage_card)
        cov_layout.setContentsMargins(16, 14, 16, 14)
        cov_layout.setSpacing(8)

        cov_title = QLabel("Zone Coverage")
        cov_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; border: none;")
        cov_sub = QLabel("Current staff positions (simplified floor plan)")
        cov_sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        cov_layout.addWidget(cov_title)
        cov_layout.addWidget(cov_sub)

        self._zone_coverage_slot = QFrame()
        self._zone_coverage_slot.setMinimumHeight(145)
        self._zone_coverage_slot.setStyleSheet(
            f"background-color: {Colors.BG_SUBTLE}; border: 1px dashed {Colors.BORDER_STRONG}; border-radius: 10px;"
        )
        self._zone_coverage_slot_layout = QVBoxLayout(self._zone_coverage_slot)
        self._zone_coverage_slot_layout.setContentsMargins(12, 12, 12, 12)
        cov_layout.addWidget(self._zone_coverage_slot, stretch=1)

        self._root.addLayout(self._bot_grid)

    def set_zone_coverage_widget(self, widget: QWidget) -> None:
        """Plug a 2D floor mapping widget into the reserved Zone Coverage slot."""
        while self._zone_coverage_slot_layout.count():
            item = self._zone_coverage_slot_layout.takeAt(0)
            old = item.widget()
            if old is not None:
                old.deleteLater()
        self._zone_coverage_slot.setStyleSheet("background: transparent; border: none;")
        self._zone_coverage_slot_layout.setContentsMargins(0, 0, 0, 0)
        self._zone_coverage_slot_layout.addWidget(widget)

    def _add_profile_metric_row(self, parent_layout: QVBoxLayout, icon_name: str, label: str) -> QLabel:
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(IconBadge(icon_name, Colors.TEXT_SECONDARY, Colors.BG_CANVAS, size=22))
        key_lbl = QLabel(label)
        key_lbl.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 13px; border: none;")
        val_lbl = QLabel("—")
        val_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none;")
        row.addWidget(key_lbl)
        row.addStretch(1)
        row.addWidget(val_lbl)
        parent_layout.addLayout(row)
        return val_lbl

    def _update_responsive_layout(self, avail_width: int) -> None:
        self._branch_pill.setVisible(avail_width >= 660)
        compact_kpi = avail_width < 780
        if compact_kpi != self._compact_kpi:
            self._compact_kpi = compact_kpi
            relayout_kpi_grid(self._kpi_grid, self._kpi_cards, compact_kpi)

        compact_sections = avail_width < 860
        if compact_sections != self._compact_sections:
            self._compact_sections = compact_sections
            for widget in (self._table_card, self._profile_card):
                self._mid_grid.removeWidget(widget)
            for widget in (self._timeline_card, self._coverage_card):
                self._bot_grid.removeWidget(widget)

            if compact_sections:
                self._mid_grid.setColumnStretch(0, 1)
                self._mid_grid.setColumnStretch(1, 0)
                self._mid_grid.addWidget(self._table_card, 0, 0)
                self._mid_grid.addWidget(self._profile_card, 1, 0)

                self._bot_grid.setColumnStretch(0, 1)
                self._bot_grid.setColumnStretch(1, 0)
                self._bot_grid.addWidget(self._timeline_card, 0, 0)
                self._bot_grid.addWidget(self._coverage_card, 1, 0)
            else:
                self._mid_grid.setColumnStretch(0, 2)
                self._mid_grid.setColumnStretch(1, 1)
                self._mid_grid.addWidget(self._table_card, 0, 0)
                self._mid_grid.addWidget(self._profile_card, 0, 1)

                self._bot_grid.setColumnStretch(0, 11)
                self._bot_grid.setColumnStretch(1, 9)
                self._bot_grid.addWidget(self._timeline_card, 0, 0)
                self._bot_grid.addWidget(self._coverage_card, 0, 1)

    def _on_period_changed(self, period: str) -> None:
        self.apply_snapshot(SampleDataProvider.get_staff(period))

    def _on_header_clicked(self, col: int) -> None:
        if col == 3:
            self._visits_sort_desc = not self._visits_sort_desc
            arrow = "▼" if self._visits_sort_desc else "▲"
            self._staff_table.setHorizontalHeaderItem(3, QTableWidgetItem(f"Service Visits {arrow}"))
            self._refresh_table()

    def _on_add_staff_clicked(self) -> None:
        dlg = _AddStaffDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name = dlg.name_edit.text().strip()
        if not name:
            return
        parts = [p for p in name.split() if p]
        initials = "".join(p[0].upper() for p in parts[:2]) or "ST"
        new_id = f"ST-{len(self._snapshot.members) + 1:03d}"
        new_member = StaffMemberDetail(
            staff_id=new_id,
            name=name,
            initials=initials,
            role=dlg.role_combo.currentText(),
            current_zone=dlg.zone_combo.currentText(),
            service_visits=0 if dlg.role_combo.currentText() == "Waiter" else None,
            on_floor=True,
            first_observed="Just now",
            tables_visited=0,
            avatar_color=Colors.TEAL,
            timeline_segments=[],
        )
        self._snapshot.members.append(new_member)
        self._snapshot.registered_staff = len(self._snapshot.members)
        self._snapshot.on_floor_now = sum(1 for m in self._snapshot.members if m.on_floor)
        self._selected_staff_id = new_id
        self.apply_snapshot(self._snapshot)

    def _on_view_live_position(self) -> None:
        self.view_live_position_requested.emit(self._selected_staff_id)
        self.navigate_requested.emit("overview")

    def apply_snapshot(self, snapshot: StaffSnapshot) -> None:
        """Bind a ``StaffSnapshot`` to KPIs, roster table, profile card, and timeline."""
        self._snapshot = snapshot
        if not any(m.staff_id == self._selected_staff_id for m in snapshot.members):
            self._selected_staff_id = snapshot.selected_staff_id

        self._branch_lbl.setText(snapshot.branch_name)
        self._kpi_registered.set_value(str(snapshot.registered_staff))
        self._kpi_on_floor.set_value(str(snapshot.on_floor_now))
        self._kpi_visits.set_value(f"{snapshot.service_visits_today:,}")
        self._kpi_zones.set_value(str(snapshot.assigned_zones))

        self._refresh_table()
        self._refresh_selected_profile()

    def _refresh_table(self) -> None:
        query = self._search_edit.text().strip().lower()
        members = [
            m
            for m in self._snapshot.members
            if not query or query in m.name.lower() or query in m.staff_id.lower()
        ]
        members.sort(
            key=lambda m: (m.service_visits is not None, m.service_visits or -1),
            reverse=self._visits_sort_desc,
        )
        self._filtered_members = members

        self._staff_table.blockSignals(True)
        self._staff_table.setRowCount(len(members))
        selected_row = -1

        for r, member in enumerate(members):
            self._staff_table.setRowHeight(r, 44)
            if member.staff_id == self._selected_staff_id:
                selected_row = r

            name_cell = QWidget()
            name_cell.setStyleSheet("background: transparent;")
            nc_layout = QHBoxLayout(name_cell)
            nc_layout.setContentsMargins(6, 4, 6, 4)
            nc_layout.setSpacing(10)
            nc_layout.addWidget(_AvatarCircle(member.initials, member.avatar_color, size=28))
            name_lbl = QLabel(member.name)
            name_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 600;")
            nc_layout.addWidget(name_lbl, stretch=1)
            self._staff_table.setCellWidget(r, 0, name_cell)

            self._staff_table.setItem(r, 1, QTableWidgetItem(member.role))
            self._staff_table.setItem(r, 2, QTableWidgetItem(member.current_zone))
            visits_txt = str(member.service_visits) if member.service_visits is not None else "—"
            visits_item = QTableWidgetItem(visits_txt)
            visits_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._staff_table.setItem(r, 3, visits_item)

            status_wrap = QWidget()
            status_wrap.setStyleSheet("background: transparent;")
            sw_layout = QHBoxLayout(status_wrap)
            sw_layout.setContentsMargins(4, 4, 4, 4)
            status_text = member.status_label or ("On floor" if member.on_floor else "Off floor")
            pill = QLabel(f"● {status_text}")
            if status_text.startswith("At "):
                pill.setStyleSheet(
                    "background-color: #DBEAFE; color: #1D4ED8; border-radius: 10px; "
                    "padding: 3px 10px; font-size: 11px; font-weight: 700;"
                )
            elif member.on_floor:
                pill.setStyleSheet(
                    "background-color: #DCFCE7; color: #15803D; border-radius: 10px; "
                    "padding: 3px 10px; font-size: 11px; font-weight: 600;"
                )
            else:
                pill.setStyleSheet(
                    f"background-color: {Colors.BG_CANVAS}; color: {Colors.TEXT_MUTED}; border-radius: 10px; "
                    "padding: 3px 10px; font-size: 11px; font-weight: 600;"
                )
            sw_layout.addWidget(pill, alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self._staff_table.setCellWidget(r, 4, status_wrap)

        if selected_row >= 0:
            self._staff_table.selectRow(selected_row)
        elif members:
            self._staff_table.selectRow(0)
            self._selected_staff_id = members[0].staff_id
        self._staff_table.blockSignals(False)

    def _on_table_selection_changed(self) -> None:
        rows = self._staff_table.selectionModel().selectedRows()
        if not rows:
            return
        row_idx = rows[0].row()
        if 0 <= row_idx < len(self._filtered_members):
            self._selected_staff_id = self._filtered_members[row_idx].staff_id
            self._refresh_selected_profile()

    def _refresh_selected_profile(self) -> None:
        member = next(
            (m for m in self._snapshot.members if m.staff_id == self._selected_staff_id),
            self._snapshot.members[0] if self._snapshot.members else None,
        )
        if member is None:
            return

        self._profile_avatar.set_avatar(member.initials, member.avatar_color)
        self._profile_name_lbl.setText(member.name)
        self._profile_id_lbl.setText(f"Staff ID: {member.staff_id}")

        self._profile_role_badge.setText(member.role)
        self._profile_role_badge.setStyleSheet(
            f"background-color: {Colors.BLUE_LIGHT}; color: {Colors.BLUE}; "
            "border-radius: 6px; padding: 2px 9px; font-size: 11px; font-weight: 600; border: none;"
        )

        status_text = member.status_label or ("On floor" if member.on_floor else "Off floor")
        self._profile_status_badge.setText(f"● {status_text}")
        if status_text.startswith("At "):
            self._profile_status_badge.setStyleSheet(
                "background-color: #DBEAFE; color: #1D4ED8; "
                "border-radius: 6px; padding: 2px 9px; font-size: 11px; font-weight: 700; border: none;"
            )
        elif member.on_floor:
            self._profile_status_badge.setStyleSheet(
                "background-color: #DCFCE7; color: #15803D; "
                "border-radius: 6px; padding: 2px 9px; font-size: 11px; font-weight: 600; border: none;"
            )
        else:
            self._profile_status_badge.setStyleSheet(
                f"background-color: {Colors.BG_CANVAS}; color: {Colors.TEXT_MUTED}; "
                "border-radius: 6px; padding: 2px 9px; font-size: 11px; font-weight: 600; border: none;"
            )

        self._zone_val_lbl.setText(member.current_zone)
        self._first_obs_val_lbl.setText(member.first_observed)
        self._visits_val_lbl.setText(str(member.service_visits) if member.service_visits is not None else "—")
        self._tables_val_lbl.setText(str(member.tables_visited))

        self._tl_sub_lbl.setText(f"Observed presence by zone for {member.name} (10 AM - 4 PM)")
        self._timeline_widget.set_timeline(self._snapshot.zones_order, member.timeline_segments)
