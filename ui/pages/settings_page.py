"""Settings page for Stream Source selection, CV camera config, and 2D Floor Calibration."""

from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ui.theme import Colors
from ui.widgets.cards import CardFrame, CleanComboBox, IconBadge, StatusPill
from ui.widgets.floor_map_2d import FloorMap2DWidget, MappedStaff2D, MappedTable2D
from ui.widgets.simple_stream_window import SimpleStreamGeneratorWindow
from vision.floor_mapper import FloorMapper
from vision.simple_stream_generator import CameraProjection3D
from vision.vision_objects import Scene, VStaff

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "vision" / "config.json"


class _SourceTagCard(QFrame):
    """Clickable tag card for choosing between CV Team VisionEngine and Simple Stream Generator."""

    clicked = pyqtSignal()

    def __init__(
        self,
        title: str,
        subtitle: str,
        badge_text: str,
        icon_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._selected = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        self._icon = IconBadge(icon_name, Colors.TEAL, Colors.TEAL_LIGHT, size=40)
        layout.addWidget(self._icon, alignment=Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self._title_lbl = QLabel(title)
        self._title_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 14px; font-weight: 700; border: none; background: transparent;"
        )
        self._badge = QLabel(badge_text)
        self._badge.setStyleSheet(
            f"background-color: {Colors.BG_CANVAS}; color: {Colors.TEXT_SECONDARY}; "
            "border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600; border: none;"
        )
        top_row.addWidget(self._title_lbl)
        top_row.addWidget(self._badge)
        top_row.addStretch(1)

        self._sub_lbl = QLabel(subtitle)
        self._sub_lbl.setWordWrap(True)
        self._sub_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none; background: transparent;"
        )

        text_col.addLayout(top_row)
        text_col.addWidget(self._sub_lbl)
        layout.addLayout(text_col, stretch=1)

        self._state_lbl = QLabel("Select")
        layout.addWidget(self._state_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        if selected:
            self.setStyleSheet(
                f"QFrame {{ background-color: {Colors.TEAL_LIGHT}; border: 2px solid {Colors.TEAL}; border-radius: 12px; }}"
            )
            self._state_lbl.setText("● Active")
            self._state_lbl.setStyleSheet(
                f"color: {Colors.TEAL_TEXT}; font-size: 12px; font-weight: 700; border: none; background: transparent;"
            )
        else:
            self.setStyleSheet(
                f"QFrame {{ background-color: {Colors.BG_SURFACE}; border: 1px solid {Colors.BORDER}; border-radius: 12px; }}"
                f"QFrame:hover {{ border-color: {Colors.BORDER_STRONG}; background-color: {Colors.BG_SUBTLE}; }}"
            )
            self._state_lbl.setText("Select")
            self._state_lbl.setStyleSheet(
                f"color: {Colors.TEXT_MUTED}; font-size: 12px; font-weight: 600; border: none; background: transparent;"
            )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _CalibrationCanvasWidget(QWidget):
    """Interactive 800x450 camera frame for picking 4 floor corners (TL -> TR -> BR -> BL)."""

    points_changed = pyqtSignal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._frame_w = 800.0
        self._frame_h = 450.0
        self._ref_cam = CameraProjection3D(800, 450)
        self._points: list[tuple[float, float]] = []
        self.setMinimumSize(320, 195)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def set_points(self, pts: list[list[float]] | list[tuple[float, float]]) -> None:
        self._points = [(float(p[0]), float(p[1])) for p in pts[:4]]
        self.update()
        self.points_changed.emit(self.points())

    def points(self) -> list[list[float]]:
        return [[p[0], p[1]] for p in self._points]

    def clear_points(self) -> None:
        self._points.clear()
        self.update()
        self.points_changed.emit([])

    def auto_fill_generator_corners(self) -> None:
        """Populate the 4 corners of the 8m x 6m floor in the 3D Simple Stream Generator."""
        fw, fd = self._ref_cam.floor_w_m, self._ref_cam.floor_d_m
        corners = [
            self._ref_cam.project_point(0.0, fd, 0.0),   # 1: Far-Left (TL)
            self._ref_cam.project_point(fw, fd, 0.0),    # 2: Far-Right (TR)
            self._ref_cam.project_point(fw, 0.0, 0.0),   # 3: Near-Right (BR)
            self._ref_cam.project_point(0.0, 0.0, 0.0),  # 4: Near-Left (BL)
        ]
        self.set_points([[round(u, 1), round(v, 1)] for u, v in corners])

    def _frame_rect(self) -> tuple[QRectF, float]:
        avail_w = max(120.0, self.width() - 8.0)
        avail_h = max(80.0, self.height() - 8.0)
        scale = min(avail_w / self._frame_w, avail_h / self._frame_h)
        w, h = self._frame_w * scale, self._frame_h * scale
        ox = (self.width() - w) / 2.0
        oy = (self.height() - h) / 2.0
        return QRectF(ox, oy, w, h), scale

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            rect, scale = self._frame_rect()
            if rect.contains(event.position()):
                u = (event.position().x() - rect.left()) / scale
                v = (event.position().y() - rect.top()) / scale
                if len(self._points) >= 4:
                    self._points.clear()
                self._points.append((round(u, 1), round(v, 1)))
                self.update()
                self.points_changed.emit(self.points())
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect, scale = self._frame_rect()

        painter.setPen(QPen(QColor("#334155"), 1.6))
        painter.setBrush(QColor("#0B1220"))
        painter.drawRoundedRect(rect, 8.0, 8.0)
        painter.setClipRect(rect)

        # Reference perspective floor trapezoid
        fw, fd = self._ref_cam.floor_w_m, self._ref_cam.floor_d_m
        ref_pts = [
            self._ref_cam.project_point(0.0, fd, 0.0),
            self._ref_cam.project_point(fw, fd, 0.0),
            self._ref_cam.project_point(fw, 0.0, 0.0),
            self._ref_cam.project_point(0.0, 0.0, 0.0),
        ]
        ref_poly = QPolygonF([QPointF(rect.left() + u * scale, rect.top() + v * scale) for u, v in ref_pts])
        painter.setPen(QPen(QColor("#334155"), 1.2))
        painter.setBrush(QColor("#162033"))
        painter.drawPolygon(ref_poly)

        # Selected polygon & numbered corner handles
        c_pts = [QPointF(rect.left() + u * scale, rect.top() + v * scale) for u, v in self._points]
        if len(c_pts) >= 2:
            painter.setPen(QPen(QColor(Colors.TEAL), 2.0))
            painter.setBrush(QColor(15, 157, 138, 45) if len(c_pts) == 4 else Qt.BrushStyle.NoBrush)
            if len(c_pts) == 4:
                painter.drawPolygon(QPolygonF(c_pts))
            else:
                for i in range(len(c_pts) - 1):
                    painter.drawLine(c_pts[i], c_pts[i + 1])

        labels = ["1: TL", "2: TR", "3: BR", "4: BL"]
        for i, pt in enumerate(c_pts):
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QColor(Colors.TEAL))
            painter.drawEllipse(pt, 5.5, 5.5)
            painter.setPen(QColor("#CCFBF1"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(QPointF(pt.x() + 7.0, pt.y() - 4.0), labels[i])

        painter.setPen(QColor("#94A3B8"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(
            rect.adjusted(10, 6, -10, -6),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
            f"Click 4 floor corners (TL → TR → BR → BL) · Selected: {len(self._points)}/4",
        )
        painter.end()


class SettingsPage(QWidget):
    """Abdullah's Settings page controlling Stream Source, CV camera config, and 2D Mapping."""

    stream_source_changed = pyqtSignal(str)  # "cv_engine" | "simple_generator"
    generator_scene_ready = pyqtSignal(object)
    mapped_entities_ready = pyqtSignal(list, list, float, float)  # tables, staff, w_m, h_m

    def __init__(self, config_path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._config_path = config_path or _DEFAULT_CONFIG_PATH
        self._source_mode = "cv_engine"
        self._generator_window: SimpleStreamGeneratorWindow | None = None
        self.floor_mapper = FloorMapper(floor_width_m=8.0, floor_height_m=6.0)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        body = QWidget()
        body.setObjectName("MainCanvas")
        scroll.setWidget(body)

        self._root = QVBoxLayout(body)
        self._root.setContentsMargins(20, 14, 20, 20)
        self._root.setSpacing(14)

        self._build_header()
        self._build_stream_source_section()
        self._build_2d_mapping_section()
        self._root.addStretch(1)

        self._load_config()
        self._apply_source_mode("cv_engine", open_generator=False)

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Settings")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub = QLabel("Stream source routing, camera configuration, and 2D floor calibration")
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col)
        header.addStretch(1)

        self._active_pill = StatusPill("● Source: CV Team Engine", active=True)
        header.addWidget(self._active_pill)
        self._root.addLayout(header)

    def _build_stream_source_section(self) -> None:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        sec_title = QLabel("1. Stream Source")
        sec_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;")
        sec_sub = QLabel(
            "Choose where Scene streams come from. External camera or video inputs pass through the CV Team's "
            "VisionEngine; selecting Simple Stream Generator opens a 15 Scenes/sec test GUI."
        )
        sec_sub.setWordWrap(True)
        sec_sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        layout.addWidget(sec_title)
        layout.addWidget(sec_sub)

        tags_row = QHBoxLayout()
        tags_row.setSpacing(12)

        self._cv_tag = _SourceTagCard(
            "CV Team VisionEngine",
            "Passes RTSP camera or local video file through the CV Team detection & tracking pipeline.",
            "External Input → CV Team",
            "live_view",
        )
        self._cv_tag.clicked.connect(lambda: self._apply_source_mode("cv_engine", open_generator=False))

        self._gen_tag = _SourceTagCard(
            "Simple Stream Generator",
            "Opens a separate 2-table + 2-staff GUI emitting 15 Scenes/sec directly for App-team testing.",
            "15 FPS Test Bench",
            "tables",
        )
        self._gen_tag.clicked.connect(lambda: self._apply_source_mode("simple_generator", open_generator=True))

        tags_row.addWidget(self._cv_tag, stretch=1)
        tags_row.addWidget(self._gen_tag, stretch=1)
        layout.addLayout(tags_row)

        # CV Team Input Config panel
        self._cv_panel = QFrame()
        self._cv_panel.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 10px; }}"
        )
        cv_layout = QVBoxLayout(self._cv_panel)
        cv_layout.setContentsMargins(16, 14, 16, 14)
        cv_layout.setSpacing(10)

        cv_hdr = QLabel("CV Team Input Configuration (vision/config.json)")
        cv_hdr.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none;")
        cv_layout.addWidget(cv_hdr)

        form = QFormLayout()
        form.setSpacing(8)

        self._input_type_combo = CleanComboBox()
        self._input_type_combo.addItems(["RTSP Camera Stream", "Local Video File (→ CV Team)"])
        self._input_type_combo.currentTextChanged.connect(self._on_cv_input_type_changed)
        form.addRow("Input Type:", self._input_type_combo)

        self._zone_spin = QSpinBox()
        self._zone_spin.setRange(1, 9999)
        self._zone_spin.setValue(51)
        form.addRow("Zone ID:", self._zone_spin)

        self._ip_edit = QLineEdit("192.168.1.100")
        self._port_spin = QSpinBox()
        self._port_spin.setRange(1, 65535)
        self._port_spin.setValue(554)
        self._stream_edit = QLineEdit("stream1")
        self._user_edit = QLineEdit("admin")
        self._pass_edit = QLineEdit("password")
        self._pass_edit.setEchoMode(QLineEdit.EchoMode.Password)

        form.addRow("Camera IP:", self._ip_edit)
        form.addRow("RTSP Port:", self._port_spin)
        form.addRow("Stream Name:", self._stream_edit)
        form.addRow("Username:", self._user_edit)
        form.addRow("Password:", self._pass_edit)

        video_row = QHBoxLayout()
        video_row.setSpacing(8)
        self._video_path_edit = QLineEdit()
        self._video_path_edit.setPlaceholderText("Select an .mp4 / .avi video to pass to CV Team...")
        browse_btn = QPushButton("Browse")
        browse_btn.setObjectName("OutlineButton")
        browse_btn.clicked.connect(self._on_browse_video)
        video_row.addWidget(self._video_path_edit, stretch=1)
        video_row.addWidget(browse_btn)
        self._video_row_widget = QWidget()
        self._video_row_widget.setLayout(video_row)
        form.addRow("Video File:", self._video_row_widget)

        cv_layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        save_btn = QPushButton("Save Camera Config")
        save_btn.setObjectName("PrimaryButton")
        save_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        save_btn.clicked.connect(self._save_config)
        btn_row.addWidget(save_btn)
        cv_layout.addLayout(btn_row)

        layout.addWidget(self._cv_panel)

        self._gen_panel = QFrame()
        self._gen_panel.setStyleSheet(
            f"QFrame {{ background-color: {Colors.TEAL_LIGHT}; border: 1px solid {Colors.TEAL_BORDER}; border-radius: 10px; }}"
        )
        gp_layout = QHBoxLayout(self._gen_panel)
        gp_layout.setContentsMargins(16, 12, 16, 12)
        gp_layout.setSpacing(12)

        gp_lbl = QLabel(
            "Simple Stream Generator is selected (15 Scenes/sec). "
            "Incoming scenes are projected onto the 2D Floor Map below in real time."
        )
        gp_lbl.setWordWrap(True)
        gp_lbl.setStyleSheet(f"color: {Colors.TEAL_TEXT}; font-size: 12px; font-weight: 500; border: none;")
        gp_layout.addWidget(gp_lbl, stretch=1)

        open_gen_btn = QPushButton("Open Generator Window")
        open_gen_btn.setObjectName("PrimaryButton")
        open_gen_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        open_gen_btn.clicked.connect(self.open_generator_window)
        gp_layout.addWidget(open_gen_btn)

        layout.addWidget(self._gen_panel)
        self._root.addWidget(card)

    def _build_2d_mapping_section(self) -> None:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        hdr = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("2. 2D Floor Mapping & Homography Calibration")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;")
        sub = QLabel(
            "Click 4 floor corners in the camera view (TL → TR → BR → BL), enter floor dimensions in meters, "
            "and calibrate to project live detections onto the 2D floor map."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        hdr.addLayout(title_col, stretch=1)

        self._cal_status_lbl = QLabel("Not Calibrated")
        self._cal_status_lbl.setStyleSheet(
            f"background-color: {Colors.AMBER_LIGHT}; color: {Colors.AMBER_TEXT}; "
            "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 700; border: none;"
        )
        hdr.addWidget(self._cal_status_lbl, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(hdr)

        # Split: Left (4-point camera picker + controls) | Right (Live 2D Floor Map)
        split = QHBoxLayout()
        split.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        self._cal_canvas = _CalibrationCanvasWidget()
        left_col.addWidget(self._cal_canvas, stretch=1)

        dim_row = QHBoxLayout()
        dim_row.setSpacing(8)

        dim_row.addWidget(QLabel("Width (m):"))
        self._floor_w_spin = QDoubleSpinBox()
        self._floor_w_spin.setRange(1.0, 100.0)
        self._floor_w_spin.setSingleStep(0.5)
        self._floor_w_spin.setValue(8.0)
        dim_row.addWidget(self._floor_w_spin)

        dim_row.addWidget(QLabel("Length (m):"))
        self._floor_h_spin = QDoubleSpinBox()
        self._floor_h_spin.setRange(1.0, 100.0)
        self._floor_h_spin.setSingleStep(0.5)
        self._floor_h_spin.setValue(6.0)
        dim_row.addWidget(self._floor_h_spin)
        dim_row.addStretch(1)
        left_col.addLayout(dim_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        auto_btn = QPushButton("Auto-Fill 3D Generator Corners")
        auto_btn.setObjectName("OutlineButton")
        auto_btn.clicked.connect(self._on_auto_fill_and_calibrate)

        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("OutlineButton")
        clear_btn.clicked.connect(self._cal_canvas.clear_points)

        cal_btn = QPushButton("Calibrate & Save")
        cal_btn.setObjectName("PrimaryButton")
        cal_btn.clicked.connect(self._on_calibrate_and_save)

        btn_row.addWidget(auto_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(cal_btn)
        left_col.addLayout(btn_row)

        right_col = QVBoxLayout()
        right_col.setSpacing(6)
        preview_lbl = QLabel("Live 2D Floor Map Preview (Meters)")
        preview_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none;")
        right_col.addWidget(preview_lbl)

        self._map_preview = FloorMap2DWidget()
        right_col.addWidget(self._map_preview, stretch=1)

        split.addLayout(left_col, stretch=11)
        split.addLayout(right_col, stretch=9)
        layout.addLayout(split)

        self._root.addWidget(card)

    def _on_auto_fill_and_calibrate(self) -> None:
        self._cal_canvas.auto_fill_generator_corners()
        self._floor_w_spin.setValue(8.0)
        self._floor_h_spin.setValue(6.0)
        self._calibrate_from_ui(save=True)

    def _on_calibrate_and_save(self) -> None:
        self._calibrate_from_ui(save=True)

    def _calibrate_from_ui(self, save: bool = True) -> None:
        pts = self._cal_canvas.points()
        if len(pts) < 4:
            QMessageBox.warning(self, "Calibration", "Please select 4 floor corner points first.")
            return
        w_m = self._floor_w_spin.value()
        h_m = self._floor_h_spin.value()
        self.floor_mapper.calibrate(pts, w_m, h_m)
        if save:
            self.floor_mapper.save_to_config(self._config_path)
        self._cal_status_lbl.setText(f"● Calibrated ({w_m:.1f}m × {h_m:.1f}m)")
        self._cal_status_lbl.setStyleSheet(
            "background-color: #DCFCE7; color: #15803D; "
            "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 700; border: none;"
        )
        self._map_preview.set_floor_dimensions(w_m, h_m, calibrated=True)

    def _on_scene_received(self, scene: Scene) -> None:
        """Project incoming Scene detections onto the 2D floor map and notify listeners."""
        self.generator_scene_ready.emit(scene)
        if not self.floor_mapper.is_calibrated():
            return

        mapped_tables: list[MappedTable2D] = []
        for tbl in scene.get_tables():
            _, _, nx, ny = self.floor_mapper.map_detection(
                tbl.get_coordinates(), tbl.get_dimensions(), track_id=None, smooth=False
            )
            mapped_tables.append(MappedTable2D(tbl.get_id(), nx, ny, len(tbl.get_occupants())))

        mapped_staff: list[MappedStaff2D] = []
        for person in scene.get_persons():
            if isinstance(person, VStaff):
                xm, ym, nx, ny = self.floor_mapper.map_detection(
                    person.get_coordinates(),
                    person.get_dimensions(),
                    track_id=person.get_track_id(),
                    smooth=True,
                )
                mapped_staff.append(MappedStaff2D(person.get_staff_id(), xm, ym, nx, ny))

        self._map_preview.update_mapped_entities(
            mapped_tables, mapped_staff, self.floor_mapper.floor_width_m, self.floor_mapper.floor_height_m
        )
        self.mapped_entities_ready.emit(
            mapped_tables, mapped_staff, self.floor_mapper.floor_width_m, self.floor_mapper.floor_height_m
        )

    def _on_cv_input_type_changed(self, text: str) -> None:
        self._video_row_widget.setEnabled("Video" in text)

    def _on_browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File for CV Team",
            "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)",
        )
        if path:
            self._video_path_edit.setText(path)

    def _apply_source_mode(self, mode: str, open_generator: bool) -> None:
        self._source_mode = mode
        is_gen = mode == "simple_generator"
        self._cv_tag.set_selected(not is_gen)
        self._gen_tag.set_selected(is_gen)
        self._cv_panel.setVisible(not is_gen)
        self._gen_panel.setVisible(is_gen)

        if is_gen:
            self._active_pill.set_state("● Source: Simple Generator (15 FPS)", True)
            if not self.floor_mapper.is_calibrated():
                self._cal_canvas.auto_fill_generator_corners()
                self._calibrate_from_ui(save=False)
            if open_generator:
                self.open_generator_window()
        else:
            self._active_pill.set_state("● Source: CV Team Engine", True)

        self.stream_source_changed.emit(mode)

    def open_generator_window(self) -> SimpleStreamGeneratorWindow:
        """Open (or focus) the secondary Simple Stream Generator GUI window."""
        if self._generator_window is None:
            self._generator_window = SimpleStreamGeneratorWindow()
            self._generator_window.scene_generated.connect(self._on_scene_received)
        self._generator_window.show()
        self._generator_window.raise_()
        self._generator_window.activateWindow()
        return self._generator_window

    def source_mode(self) -> str:
        return self._source_mode

    def _load_config(self) -> None:
        if self._config_path.exists():
            try:
                data = json.loads(self._config_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
            zones = data.get("zones") or []
            if zones:
                z0 = zones[0]
                self._zone_spin.setValue(int(z0.get("zone_id", 51)))
                self._ip_edit.setText(str(z0.get("camera_ip", "192.168.1.100")))
                self._port_spin.setValue(int(z0.get("camera_port", 554)))
                self._stream_edit.setText(str(z0.get("stream", "stream1")))
            self._user_edit.setText(str(data.get("username", "admin")))
            self._pass_edit.setText(str(data.get("password", "password")))
            if data.get("video_path"):
                self._video_path_edit.setText(str(data["video_path"]))

        if self.floor_mapper.load_from_config(self._config_path):
            self._cal_canvas.set_points(self.floor_mapper.camera_points)
            self._floor_w_spin.setValue(self.floor_mapper.floor_width_m)
            self._floor_h_spin.setValue(self.floor_mapper.floor_height_m)
            self._calibrate_from_ui(save=False)

        self._on_cv_input_type_changed(self._input_type_combo.currentText())

    def _save_config(self) -> None:
        data: dict = {}
        if self._config_path.exists():
            try:
                data = json.loads(self._config_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        zones = data.get("zones") or [{}]
        zones[0].update(
            {
                "zone_id": self._zone_spin.value(),
                "camera_ip": self._ip_edit.text().strip(),
                "camera_port": self._port_spin.value(),
                "stream": self._stream_edit.text().strip(),
            }
        )
        data["zones"] = zones
        data["username"] = self._user_edit.text().strip()
        data["password"] = self._pass_edit.text()
        data["stream_source"] = self._source_mode
        if self._video_path_edit.text().strip():
            data["video_path"] = self._video_path_edit.text().strip()

        self._config_path.write_text(json.dumps(data, indent=4), encoding="utf-8")
        QMessageBox.information(self, "Settings Saved", f"Configuration saved to:\n{self._config_path}")
