"""Settings page with unified Real/Simulation stream preview, per-camera config, and Edit Configuration window."""

from __future__ import annotations

import copy
import json
import re
import socket
from pathlib import Path
from urllib.parse import urlparse

import cv2
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ui.theme import Colors
from ui.widgets.cards import CardFrame, CleanComboBox, IconBadge, StatusPill
from ui.widgets.floor_map_2d import FloorMap2DWidget, MappedCustomer2D, MappedStaff2D, MappedTable2D
from ui.widgets.simple_stream_window import SimpleStreamGeneratorWindow
from vision.floor_mapper import FloorMapper
from vision.simple_stream_generator import CameraProjection3D, SimpleStreamGenerator
from vision.vision_objects import Scene, VStaff

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "vision" / "config.json"
_APP_ZONE_NAMES = ["Main Hall", "Terrace", "Service Counter", "Entrance", "Kitchen Pass"]


def _table_centroid(pts: list[list[float]]) -> tuple[float, float]:
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _safe_table_id(raw_id: object, fallback: int) -> int:
    """Safely convert numeric or legacy string table IDs (e.g. '51-table-1') to an int."""
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return raw_id
    if isinstance(raw_id, str):
        text = raw_id.strip()
        if text.isdigit():
            return int(text)
        m = re.search(r"(\d+)$", text)
        if m:
            return int(m.group(1))
    return fallback


def _is_ui_configured_table(table: object) -> bool:
    """Accept only tables configured via the UI 4-point polygon selector."""
    if not isinstance(table, dict):
        return False
    pts = table.get("camera_points")
    return isinstance(pts, list) and len(pts) == 4


def _project_table_corners(
    floor_mapper: FloorMapper,
    camera_points: list[list[float]],
) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    """Project all 4 floor-base table corners into meters & [0..1] first, then compute metric centroid."""
    raw_m: list[tuple[float, float]] = []
    poly_m: list[list[float]] = []
    poly_norm: list[list[float]] = []
    for pt in camera_points:
        xm, ym = floor_mapper.project_to_meters((float(pt[0]), float(pt[1])))
        nx, ny = floor_mapper.project_to_normalized(xm, ym, clamp=True)
        raw_m.append((xm, ym))
        poly_m.append([round(xm, 2), round(ym, 2)])
        poly_norm.append([round(nx, 4), round(ny, 4)])
    cx_m = sum(p[0] for p in raw_m) / len(raw_m)
    cy_m = sum(p[1] for p in raw_m) / len(raw_m)
    cnx, cny = floor_mapper.project_to_normalized(cx_m, cy_m, clamp=True)
    return poly_m, poly_norm, [round(cx_m, 2), round(cy_m, 2)], [round(cnx, 4), round(cny, 4)]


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


class _CameraStreamCanvas(QWidget):
    """Stream viewer + overlay widget used both as read-only summary preview and large interactive editor."""

    floor_points_changed = pyqtSignal(list)
    table_polygon_completed = pyqtSignal(list)
    cursor_moved = pyqtSignal(float, float)

    def __init__(self, interactive: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._interactive = interactive
        self._mode = "view" if not interactive else "floor"  # "view" | "floor" | "table"
        self._source_mode = "cv_engine"  # "cv_engine" | "simple_generator"

        self._frame_w = 800.0
        self._frame_h = 450.0
        self._ref_cam = CameraProjection3D(800, 450)

        self._video_image: QImage | None = None
        self._live_scene: Scene | None = None
        self._sim_generator: SimpleStreamGenerator | None = None
        self._stream_status_note = ""

        self._floor_points: list[tuple[float, float]] = []
        self._draft_table_points: list[tuple[float, float]] = []
        self._tables: list[dict] = []

        self.setMouseTracking(interactive)
        if interactive:
            self.setMinimumSize(640, 360)
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        else:
            self.setMinimumSize(320, 185)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_interactive(self, interactive: bool) -> None:
        self._interactive = interactive
        self.setMouseTracking(interactive)
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor if interactive else Qt.CursorShape.ArrowCursor))

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        if mode != "table":
            self._draft_table_points.clear()
        if self._interactive:
            self.setCursor(
                QCursor(Qt.CursorShape.CrossCursor if mode in ("floor", "table") else Qt.CursorShape.ArrowCursor)
            )
        self.update()

    def mode(self) -> str:
        return self._mode

    def set_source_mode(self, mode: str) -> None:
        self._source_mode = mode
        self.update()

    def set_video_frame(self, image: QImage | None, note: str = "") -> None:
        self._video_image = image
        self._stream_status_note = note
        if image is not None and not image.isNull():
            self._frame_w = float(image.width())
            self._frame_h = float(image.height())
        else:
            self._frame_w = 800.0
            self._frame_h = 450.0
        self.update()

    def set_live_scene(self, scene: Scene | None) -> None:
        self._live_scene = scene
        self.update()

    def set_sim_generator(self, generator: SimpleStreamGenerator | None) -> None:
        self._sim_generator = generator
        self.update()

    def set_stream_note(self, note: str) -> None:
        self._stream_status_note = note
        self.update()

    def set_floor_points(self, pts: list[list[float]] | list[tuple[float, float]]) -> None:
        self._floor_points = [(float(p[0]), float(p[1])) for p in pts[:4]]
        self.update()

    def floor_points(self) -> list[list[float]]:
        return [[p[0], p[1]] for p in self._floor_points]

    def set_tables(self, tables: list[dict]) -> None:
        self._tables = [copy.deepcopy(t) for t in tables]
        self.update()

    def tables(self) -> list[dict]:
        return [copy.deepcopy(t) for t in self._tables]

    def clear_floor_points(self) -> None:
        self._floor_points.clear()
        self.update()
        self.floor_points_changed.emit([])

    def clear_draft_table(self) -> None:
        self._draft_table_points.clear()
        self.update()

    def auto_fill_generator_corners(self) -> list[list[float]]:
        """Populate the 4 corners of the 8m x 6m floor in the 3D Simple Stream Generator."""
        fw, fd = self._ref_cam.floor_w_m, self._ref_cam.floor_d_m
        corners = [
            self._ref_cam.project_point(0.0, fd, 0.0),   # 1: TL (far-left)
            self._ref_cam.project_point(fw, fd, 0.0),    # 2: TR (far-right)
            self._ref_cam.project_point(fw, 0.0, 0.0),   # 3: BR (near-right)
            self._ref_cam.project_point(0.0, 0.0, 0.0),  # 4: BL (near-left)
        ]
        pts = [[round(u, 1), round(v, 1)] for u, v in corners]
        self._floor_points = [(p[0], p[1]) for p in pts]
        self.update()
        self.floor_points_changed.emit(pts)
        return pts

    def _frame_rect(self) -> tuple[QRectF, float]:
        avail_w = max(120.0, self.width() - 8.0)
        avail_h = max(80.0, self.height() - 8.0)
        scale = min(avail_w / self._frame_w, avail_h / self._frame_h)
        w, h = self._frame_w * scale, self._frame_h * scale
        ox = (self.width() - w) / 2.0
        oy = (self.height() - h) / 2.0
        return QRectF(ox, oy, w, h), scale

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._interactive:
            rect, scale = self._frame_rect()
            if rect.contains(event.position()):
                u = (event.position().x() - rect.left()) / scale
                v = (event.position().y() - rect.top()) / scale
                self.cursor_moved.emit(round(u, 1), round(v, 1))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._interactive and event.button() == Qt.MouseButton.LeftButton:
            rect, scale = self._frame_rect()
            if rect.contains(event.position()) and self._mode in ("floor", "table"):
                u = round((event.position().x() - rect.left()) / scale, 1)
                v = round((event.position().y() - rect.top()) / scale, 1)
                if self._mode == "floor":
                    if len(self._floor_points) >= 4:
                        self._floor_points.clear()
                    self._floor_points.append((u, v))
                    self.update()
                    self.floor_points_changed.emit(self.floor_points())
                elif self._mode == "table":
                    self._draft_table_points.append((u, v))
                    if len(self._draft_table_points) == 4:
                        poly = [[p[0], p[1]] for p in self._draft_table_points]
                        self._draft_table_points.clear()
                        self.update()
                        self.table_polygon_completed.emit(poly)
                    else:
                        self.update()
        super().mouseReleaseEvent(event)

    def _to_canvas(self, u: float, v: float, rect: QRectF, scale: float) -> QPointF:
        return QPointF(rect.left() + u * scale, rect.top() + v * scale)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect, scale = self._frame_rect()

        painter.setPen(QPen(QColor("#334155"), 1.6))
        painter.setBrush(QColor("#0B1220"))
        painter.drawRoundedRect(rect, 8.0, 8.0)
        painter.setClipRect(rect)

        # 1. Stream background: real video frame OR perspective simulation view
        if self._video_image is not None and not self._video_image.isNull():
            painter.drawImage(rect, self._video_image)
        else:
            self._paint_simulation_or_camera_backdrop(painter, rect, scale)

        # 2. Live detected entities from simulation Scene (if streaming)
        if self._live_scene is not None and self._source_mode == "simple_generator":
            self._paint_live_scene_overlay(painter, rect, scale)

        # 3. Configured 2D floor mapping polygon + points
        f_pts = [self._to_canvas(u, v, rect, scale) for u, v in self._floor_points]
        if len(f_pts) >= 2:
            painter.setPen(QPen(QColor(Colors.TEAL), 2.0))
            painter.setBrush(QColor(15, 157, 138, 40) if len(f_pts) == 4 else Qt.BrushStyle.NoBrush)
            if len(f_pts) == 4:
                painter.drawPolygon(QPolygonF(f_pts))
            else:
                for i in range(len(f_pts) - 1):
                    painter.drawLine(f_pts[i], f_pts[i + 1])

        floor_labels = ["1: TL", "2: TR", "3: BR", "4: BL"]
        for i, pt in enumerate(f_pts):
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QColor(Colors.TEAL))
            painter.drawEllipse(pt, 5.0 if self._interactive else 4.0, 5.0 if self._interactive else 4.0)
            painter.setPen(QColor("#CCFBF1"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(QPointF(pt.x() + 6.0, pt.y() - 4.0), floor_labels[i])

        # 4. Configured table polygons + labels
        for tbl in self._tables:
            pts_raw = tbl.get("camera_points") or []
            if len(pts_raw) != 4:
                continue
            t_pts = [self._to_canvas(float(p[0]), float(p[1]), rect, scale) for p in pts_raw]
            painter.setPen(QPen(QColor("#F59E0B"), 2.2))
            painter.setBrush(QColor(245, 158, 11, 55))
            painter.drawPolygon(QPolygonF(t_pts))

            for tp in t_pts:
                painter.setPen(QPen(QColor("#FFFFFF"), 1.0))
                painter.setBrush(QColor("#F59E0B"))
                painter.drawEllipse(tp, 3.5, 3.5)

            cx = sum(p.x() for p in t_pts) / 4.0
            cy = sum(p.y() for p in t_pts) / 4.0
            label = str(tbl.get("label", "Table"))
            badge = QRectF(cx - 34, cy - 10, 68, 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 205))
            painter.drawRoundedRect(badge, 4.0, 4.0)
            painter.setPen(QColor("#FDE68A"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

        # 5. In-progress draft table polygon
        if self._draft_table_points:
            d_pts = [self._to_canvas(u, v, rect, scale) for u, v in self._draft_table_points]
            painter.setPen(QPen(QColor("#FB923C"), 2.0, Qt.PenStyle.DashLine))
            for i in range(len(d_pts) - 1):
                painter.drawLine(d_pts[i], d_pts[i + 1])
            for idx, dp in enumerate(d_pts):
                painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
                painter.setBrush(QColor("#FB923C"))
                painter.drawEllipse(dp, 5.0, 5.0)
                painter.setPen(QColor("#FFEDD5"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(QPointF(dp.x() + 6.0, dp.y() - 4.0), f"T{idx + 1}")

        # 6. Status badge inside top-left of stream
        badge_text = self._build_stream_badge()
        if badge_text:
            painter.setPen(QColor("#CBD5E1"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            painter.drawText(
                rect.adjusted(10, 6, -10, -6),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                badge_text,
            )

        painter.end()

    def _build_stream_badge(self) -> str:
        if self._interactive:
            if self._mode == "floor":
                return f"Add 2D Mapping Points: click 4 floor corners (TL → TR → BR → BL) · {len(self._floor_points)}/4"
            if self._mode == "table":
                return (
                    "Add Table: click 4 FLOOR-BASE corners (where table meets the floor, not tabletop) "
                    f"· {len(self._draft_table_points)}/4"
                )
            return f"Preview Mode · 2D Points: {len(self._floor_points)}/4 · Tables: {len(self._tables)}"
        if self._stream_status_note:
            return self._stream_status_note
        src = "Simulation Stream" if self._source_mode == "simple_generator" else "Camera Stream Preview"
        return f"{src} · 2D Pts: {len(self._floor_points)}/4 · Tables: {len(self._tables)}"

    def _paint_simulation_or_camera_backdrop(self, painter: QPainter, rect: QRectF, scale: float) -> None:
        fw, fd = self._ref_cam.floor_w_m, self._ref_cam.floor_d_m
        ref_pts = [
            self._ref_cam.project_point(0.0, fd, 0.0),
            self._ref_cam.project_point(fw, fd, 0.0),
            self._ref_cam.project_point(fw, 0.0, 0.0),
            self._ref_cam.project_point(0.0, 0.0, 0.0),
        ]
        ref_poly = QPolygonF([self._to_canvas(u, v, rect, scale) for u, v in ref_pts])
        painter.setPen(QPen(QColor("#334155"), 1.2))
        painter.setBrush(QColor("#162033"))
        painter.drawPolygon(ref_poly)

        painter.setPen(QPen(QColor(148, 163, 184, 32), 1.0))
        for xm in range(1, int(fw)):
            p1 = self._to_canvas(*self._ref_cam.project_point(float(xm), 0.0, 0.0), rect, scale)
            p2 = self._to_canvas(*self._ref_cam.project_point(float(xm), fd, 0.0), rect, scale)
            painter.drawLine(p1, p2)
        for ym in range(1, int(fd)):
            p1 = self._to_canvas(*self._ref_cam.project_point(0.0, float(ym), 0.0), rect, scale)
            p2 = self._to_canvas(*self._ref_cam.project_point(fw, float(ym), 0.0), rect, scale)
            painter.drawLine(p1, p2)

        if self._source_mode == "cv_engine" and self._video_image is None:
            painter.setPen(QColor("#64748B"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(
                rect.adjusted(12, 28, -12, -12),
                Qt.AlignmentFlag.AlignCenter,
                self._stream_status_note or "Camera Stream Offline — click 'Edit Configuration' to configure or attach video/RTSP",
            )

    def _paint_live_scene_overlay(self, painter: QPainter, rect: QRectF, scale: float) -> None:
        if self._live_scene is None:
            return
        if self._sim_generator is not None:
            # Draw each simulated table's faint 2D bbox + bright Z=0 floor-base footprint so clicks align with floor plane
            cam = self._sim_generator.camera
            for stbl in self._sim_generator.tables:
                _, (bx, by, bw, bh) = cam.project_box_3d(stbl)
                box = QRectF(rect.left() + bx * scale, rect.top() + by * scale, bw * scale, bh * scale)
                painter.setPen(QPen(QColor(56, 189, 248, 85), 1.0, Qt.PenStyle.DotLine))
                painter.setBrush(QColor(56, 189, 248, 14))
                painter.drawRect(box)

                hx, hy = stbl.w_m / 2.0, stbl.d_m / 2.0
                base_3d = [
                    (stbl.x_m - hx, stbl.y_m + hy, 0.0),
                    (stbl.x_m + hx, stbl.y_m + hy, 0.0),
                    (stbl.x_m + hx, stbl.y_m - hy, 0.0),
                    (stbl.x_m - hx, stbl.y_m - hy, 0.0),
                ]
                base_pts = [
                    self._to_canvas(*cam.project_point(x, y, z), rect, scale)
                    for x, y, z in base_3d
                ]
                painter.setPen(QPen(QColor("#38BDF8"), 2.0, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(56, 189, 248, 42))
                painter.drawPolygon(QPolygonF(base_pts))
                for bp in base_pts:
                    painter.setPen(QPen(QColor("#FFFFFF"), 1.0))
                    painter.setBrush(QColor("#38BDF8"))
                    painter.drawEllipse(bp, 3.5, 3.5)
                cx = sum(p.x() for p in base_pts) / 4.0
                cy = sum(p.y() for p in base_pts) / 4.0
                painter.setPen(QColor("#BAE6FD"))
                painter.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
                painter.drawText(
                    QRectF(cx - 46, cy - 9, 92, 18),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{stbl.entity_id} Base (Z=0)",
                )
        else:
            for tbl in self._live_scene.get_tables():
                x, y = tbl.get_coordinates()
                w, h = tbl.get_dimensions()
                box = QRectF(rect.left() + x * scale, rect.top() + y * scale, w * scale, h * scale)
                painter.setPen(QPen(QColor("#38BDF8"), 1.4, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(56, 189, 248, 25))
                painter.drawRect(box)

        for person in self._live_scene.get_persons():
            x, y = person.get_coordinates()
            w, h = person.get_dimensions()
            box = QRectF(rect.left() + x * scale, rect.top() + y * scale, w * scale, h * scale)
            is_staff = isinstance(person, VStaff)
            col = QColor("#10B981") if is_staff else QColor("#A855F7")
            painter.setPen(QPen(col, 1.8))
            painter.setBrush(QColor(col.red(), col.green(), col.blue(), 40))
            painter.drawRect(box)


class _EditConfigurationDialog(QDialog):
    """Large live-stream dialog for adding 2D Mapping Points and Table boxes."""

    def __init__(
        self,
        cam_title: str,
        source_mode: str,
        stream_uri: str | None,
        floor_points: list[list[float]],
        floor_w_m: float,
        floor_h_m: float,
        tables: list[dict],
        initial_scene: Scene | None = None,
        sim_generator: SimpleStreamGenerator | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit Camera Configuration — {cam_title}")
        self.resize(1080, 700)
        self.setMinimumSize(860, 560)
        self.setStyleSheet(f"QDialog {{ background-color: {Colors.BG_SURFACE}; }}")

        self._source_mode = source_mode
        self._stream_uri = stream_uri
        self._cap: cv2.VideoCapture | None = None
        self._video_timer: QTimer | None = None
        self._external_sim_gen = sim_generator
        self._sim_fallback_gen: SimpleStreamGenerator | None = None
        self._sim_timer: QTimer | None = None
        self._has_external_scene = initial_scene is not None
        self._tables: list[dict] = copy.deepcopy(tables)
        self._last_cursor = (0.0, 0.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Top toolbar with the 2 requested buttons: Add 2D Mapping Points + Add Table
        top = QHBoxLayout()
        top.setSpacing(10)

        title_lbl = QLabel(cam_title)
        title_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
        top.addWidget(title_lbl)
        top.addStretch(1)

        self._btn_add_floor = QPushButton("Add 2D Mapping Points")
        self._btn_add_floor.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._btn_add_floor.clicked.connect(lambda: self._set_mode("floor"))

        self._btn_add_table = QPushButton("Add Table")
        self._btn_add_table.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._btn_add_table.clicked.connect(lambda: self._set_mode("table"))

        top.addWidget(self._btn_add_floor)
        top.addWidget(self._btn_add_table)
        root.addLayout(top)

        # Sub-toolbar for contextual controls (Floor dimensions OR Table Label)
        sub_bar = QFrame()
        sub_bar.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 8px; }}"
        )
        sub_layout = QHBoxLayout(sub_bar)
        sub_layout.setContentsMargins(12, 8, 12, 8)
        sub_layout.setSpacing(10)

        sub_layout.addWidget(QLabel("Floor Width (m):"))
        self._w_spin = QDoubleSpinBox()
        self._w_spin.setRange(1.0, 100.0)
        self._w_spin.setSingleStep(0.5)
        self._w_spin.setValue(floor_w_m)
        sub_layout.addWidget(self._w_spin)

        sub_layout.addWidget(QLabel("Length (m):"))
        self._h_spin = QDoubleSpinBox()
        self._h_spin.setRange(1.0, 100.0)
        self._h_spin.setSingleStep(0.5)
        self._h_spin.setValue(floor_h_m)
        sub_layout.addWidget(self._h_spin)

        if source_mode == "simple_generator":
            auto_btn = QPushButton("Auto-Fill 3D Sim Corners")
            auto_btn.setObjectName("OutlineButton")
            auto_btn.clicked.connect(self._on_auto_fill_sim)
            sub_layout.addWidget(auto_btn)

        sub_layout.addSpacing(12)
        sub_layout.addWidget(QLabel("Next Table Label:"))
        self._table_label_edit = QLineEdit(f"Table {len(self._tables) + 1:02d}")
        self._table_label_edit.setFixedWidth(120)
        sub_layout.addWidget(self._table_label_edit)

        undo_tbl_btn = QPushButton("Undo Last Table")
        undo_tbl_btn.setObjectName("OutlineButton")
        undo_tbl_btn.clicked.connect(self._on_undo_table)
        sub_layout.addWidget(undo_tbl_btn)

        sub_layout.addStretch(1)
        root.addWidget(sub_bar)

        # Large Live Stream Canvas
        self._canvas = _CameraStreamCanvas(interactive=True, parent=self)
        self._canvas.set_source_mode(source_mode)
        self._canvas.set_floor_points(floor_points)
        self._canvas.set_tables(self._tables)
        if initial_scene is not None:
            self._canvas.set_live_scene(initial_scene)
        self._canvas.floor_points_changed.connect(self._on_floor_pts_changed)
        self._canvas.table_polygon_completed.connect(self._on_table_completed)
        self._canvas.cursor_moved.connect(self._on_cursor_moved)
        root.addWidget(self._canvas, stretch=1)

        # Bottom action bar
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px;")
        bottom.addWidget(self._status_lbl, stretch=1)

        clear_pts_btn = QPushButton("Clear 2D Points")
        clear_pts_btn.setObjectName("OutlineButton")
        clear_pts_btn.clicked.connect(self._canvas.clear_floor_points)

        clear_tbl_btn = QPushButton("Clear All Tables")
        clear_tbl_btn.setObjectName("OutlineButton")
        clear_tbl_btn.clicked.connect(self._on_clear_tables)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("OutlineButton")
        cancel_btn.clicked.connect(self.reject)

        confirm_btn = QPushButton("Confirm & Save")
        confirm_btn.setObjectName("PrimaryButton")
        confirm_btn.clicked.connect(self.accept)

        bottom.addWidget(clear_pts_btn)
        bottom.addWidget(clear_tbl_btn)
        bottom.addWidget(cancel_btn)
        bottom.addWidget(confirm_btn)
        root.addLayout(bottom)

        self._set_mode("floor")
        self._start_stream_feed()

    def on_live_scene(self, scene: Scene) -> None:
        if self._source_mode == "simple_generator":
            self._has_external_scene = True
            self._canvas.set_live_scene(scene)

    def _is_rtsp_reachable(self, uri: str) -> bool:
        try:
            parsed = urlparse(uri)
            host = parsed.hostname
            port = parsed.port or 554
            if not host:
                return False
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            return False

    def _start_stream_feed(self) -> None:
        if self._source_mode == "simple_generator":
            if self._external_sim_gen is not None:
                self._canvas.set_sim_generator(self._external_sim_gen)
            else:
                self._sim_fallback_gen = SimpleStreamGenerator()
                self._canvas.set_sim_generator(self._sim_fallback_gen)
            self._sim_timer = QTimer(self)
            self._sim_timer.timeout.connect(self._tick_sim_fallback)
            self._sim_timer.start(66)
            self._tick_sim_fallback()
            return

        if not self._stream_uri:
            return
        is_rtsp = self._stream_uri.lower().startswith("rtsp://")
        if is_rtsp:
            if not self._is_rtsp_reachable(self._stream_uri):
                self._canvas.set_stream_note("RTSP stream offline — you can still mark 2D points & tables")
                return
        elif not Path(self._stream_uri).exists():
            self._canvas.set_stream_note(f"Video file not found: {self._stream_uri}")
            return

        cap = cv2.VideoCapture(self._stream_uri)
        if not cap.isOpened():
            cap.release()
            self._canvas.set_stream_note(f"Stream unreachable: {self._stream_uri} (you can still mark coordinates)")
            return

        self._cap = cap
        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._grab_video_frame)
        self._video_timer.start(66)  # ~15 FPS preview
        self._grab_video_frame()

    def _tick_sim_fallback(self) -> None:
        if not self._has_external_scene and self._sim_fallback_gen is not None:
            self._canvas.set_live_scene(self._sim_fallback_gen.step())

    def _grab_video_frame(self) -> None:
        if self._cap is None:
            return
        ok, frame = self._cap.read()
        if not ok:
            # Loop local video files for continuous preview
            if self._stream_uri and not self._stream_uri.lower().startswith("rtsp://"):
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._canvas.set_video_frame(qimg)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_stream_feed()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._stop_stream_feed()
        super().done(result)

    def _stop_stream_feed(self) -> None:
        if self._sim_timer is not None:
            self._sim_timer.stop()
            self._sim_timer = None
        if self._video_timer is not None:
            self._video_timer.stop()
            self._video_timer = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _set_mode(self, mode: str) -> None:
        self._canvas.set_mode(mode)
        self._btn_add_floor.setObjectName("PrimaryButton" if mode == "floor" else "OutlineButton")
        self._btn_add_table.setObjectName("PrimaryButton" if mode == "table" else "OutlineButton")
        for b in (self._btn_add_floor, self._btn_add_table):
            b.style().unpolish(b)
            b.style().polish(b)
        self._update_status()

    def _on_auto_fill_sim(self) -> None:
        self._canvas.auto_fill_generator_corners()
        self._w_spin.setValue(8.0)
        self._h_spin.setValue(6.0)
        self._update_status()

    def _on_floor_pts_changed(self, _pts: list) -> None:
        self._update_status()

    def _on_table_completed(self, pts: list[list[float]]) -> None:
        label = self._table_label_edit.text().strip() or f"Table {len(self._tables) + 1:02d}"
        self._tables.append({
            "table_id": len(self._tables) + 1,
            "label": label,
            "camera_points": pts,
        })
        self._canvas.set_tables(self._tables)
        self._table_label_edit.setText(f"Table {len(self._tables) + 1:02d}")
        self._update_status()

    def _on_undo_table(self) -> None:
        if self._tables:
            self._tables.pop()
            self._canvas.set_tables(self._tables)
            self._table_label_edit.setText(f"Table {len(self._tables) + 1:02d}")
            self._update_status()

    def _on_clear_tables(self) -> None:
        self._tables.clear()
        self._canvas.clear_draft_table()
        self._canvas.set_tables([])
        self._table_label_edit.setText("Table 01")
        self._update_status()

    def _on_cursor_moved(self, u: float, v: float) -> None:
        self._last_cursor = (u, v)
        self._update_status()

    def _update_status(self) -> None:
        mode = self._canvas.mode()
        pts_cnt = len(self._canvas.floor_points())
        tbl_cnt = len(self._tables)
        action = (
            "Click 4 floor corners (TL → TR → BR → BL)"
            if mode == "floor"
            else "Click 4 FLOOR-BASE corners around the table (on the floor, not tabletop)"
        )
        self._status_lbl.setText(
            f"{action}  |  Cursor: ({self._last_cursor[0]:.1f}, {self._last_cursor[1]:.1f}) px  "
            f"|  2D Pts: {pts_cnt}/4  |  Tables: {tbl_cnt}"
        )

    def result_config(self) -> tuple[list[list[float]], float, float, list[dict]]:
        return (
            self._canvas.floor_points(),
            float(self._w_spin.value()),
            float(self._h_spin.value()),
            copy.deepcopy(self._tables),
        )


class SettingsPage(QWidget):
    """Settings page with unified Real/Simulation stream preview and Edit Configuration window."""

    stream_source_changed = pyqtSignal(str)  # "cv_engine" | "simple_generator"
    generator_scene_ready = pyqtSignal(object)
    cv_scene_ready = pyqtSignal(object)
    mapped_entities_ready = pyqtSignal(list, list, float, float, list)  # tables, staff, w_m, h_m, customers
    config_updated = pyqtSignal()

    def __init__(self, config_path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._config_path = config_path or _DEFAULT_CONFIG_PATH
        self._source_mode = "cv_engine"
        self._generator_window: SimpleStreamGeneratorWindow | None = None
        self._active_edit_dialog: _EditConfigurationDialog | None = None
        self._last_scene: Scene | None = None

        self._config_data: dict = {"zones": [], "username": "admin", "password": "password"}
        self._active_cam_idx = 0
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
        self._build_configured_preview_section()
        self._root.addStretch(1)

        self._load_config()
        initial_mode = str(self._config_data.get("stream_source", "cv_engine"))
        if initial_mode not in ("cv_engine", "simple_generator"):
            initial_mode = "cv_engine"
        self._apply_source_mode(initial_mode, open_generator=False, persist=False)

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Settings")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub = QLabel("Stream routing, per-camera zone mapping, 2D floor calibration & table configuration")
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

        sec_title = QLabel("1. Stream Source & Camera Selection")
        sec_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;")
        sec_sub = QLabel(
            "Choose between Real Cameras / Local Video (CV Team Engine) or the 15 FPS Simple Stream Generator. "
            "Both share the same per-camera 2D calibration and table configuration flow."
        )
        sec_sub.setWordWrap(True)
        sec_sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        layout.addWidget(sec_title)
        layout.addWidget(sec_sub)

        # Explicit Pipeline Source Radio Selector
        radio_bar = QFrame()
        radio_bar.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 10px; }}"
        )
        rb_layout = QHBoxLayout(radio_bar)
        rb_layout.setContentsMargins(14, 10, 14, 10)
        rb_layout.setSpacing(18)

        rb_title = QLabel("Active Pipeline Mode:")
        rb_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none;")
        rb_layout.addWidget(rb_title)

        radio_style = (
            f"QRadioButton {{ color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 600; spacing: 8px; border: none; }}"
            f"QRadioButton::indicator {{ width: 16px; height: 16px; border-radius: 8px; border: 2px solid {Colors.BORDER_STRONG}; background: {Colors.BG_SURFACE}; }}"
            f"QRadioButton::indicator:checked {{ border: 5px solid {Colors.TEAL}; background: {Colors.BG_SURFACE}; }}"
        )
        self._radio_cv = QRadioButton("Live Stream (CV VisionEngine)")
        self._radio_cv.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._radio_cv.setStyleSheet(radio_style)

        self._radio_sim = QRadioButton("Simulator (Simple Stream Generator)")
        self._radio_sim.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._radio_sim.setStyleSheet(radio_style)

        self._pipeline_radio_group = QButtonGroup(self)
        self._pipeline_radio_group.addButton(self._radio_cv)
        self._pipeline_radio_group.addButton(self._radio_sim)

        self._radio_cv.toggled.connect(
            lambda checked: self._apply_source_mode("cv_engine", open_generator=False) if checked else None
        )
        self._radio_sim.toggled.connect(
            lambda checked: self._apply_source_mode("simple_generator", open_generator=False) if checked else None
        )

        rb_layout.addWidget(self._radio_cv)
        rb_layout.addWidget(self._radio_sim)
        rb_layout.addStretch(1)
        layout.addWidget(radio_bar)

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

        # Shared Camera & Zone Alignment Bar (works for both Real & Simulation)
        cam_bar = QFrame()
        cam_bar.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 10px; }}"
        )
        cb_layout = QVBoxLayout(cam_bar)
        cb_layout.setContentsMargins(14, 12, 14, 12)
        cb_layout.setSpacing(10)

        cam_row = QHBoxLayout()
        cam_row.setSpacing(8)
        cam_lbl = QLabel("Active Camera:")
        cam_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-weight: 700; border: none;")
        self._camera_combo = CleanComboBox()
        self._camera_combo.currentIndexChanged.connect(self._on_camera_selected)
        add_cam_btn = QPushButton("+ Add Camera")
        add_cam_btn.setObjectName("OutlineButton")
        add_cam_btn.clicked.connect(self._on_add_camera)
        cam_row.addWidget(cam_lbl)
        cam_row.addWidget(self._camera_combo, stretch=1)
        cam_row.addWidget(add_cam_btn)
        cb_layout.addLayout(cam_row)

        zone_row = QHBoxLayout()
        zone_row.setSpacing(10)
        zone_row.addWidget(QLabel("CV Zone ID:"))
        self._zone_spin = QSpinBox()
        self._zone_spin.setRange(1, 9999)
        self._zone_spin.setValue(51)
        zone_row.addWidget(self._zone_spin)

        zone_row.addWidget(QLabel("App Zone Name:"))
        self._zone_name_combo = CleanComboBox()
        self._zone_name_combo.setEditable(True)
        self._zone_name_combo.addItems(_APP_ZONE_NAMES)
        zone_row.addWidget(self._zone_name_combo, stretch=1)
        cb_layout.addLayout(zone_row)

        layout.addWidget(cam_bar)

        # Real Camera / Video Input Panel
        self._cv_panel = QFrame()
        self._cv_panel.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 10px; }}"
        )
        cv_layout = QVBoxLayout(self._cv_panel)
        cv_layout.setContentsMargins(14, 12, 14, 12)
        cv_layout.setSpacing(8)

        form = QFormLayout()
        form.setSpacing(8)

        self._input_type_combo = CleanComboBox()
        self._input_type_combo.addItems(["RTSP Camera Stream", "Local Video File (→ CV Team)"])
        self._input_type_combo.currentTextChanged.connect(self._on_cv_input_type_changed)
        form.addRow("Input Type:", self._input_type_combo)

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
        self._video_path_edit.setPlaceholderText("Select an .mp4 / .avi video for real-frame preview & CV Team...")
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
        save_btn.clicked.connect(self._on_save_camera_clicked)
        btn_row.addWidget(save_btn)
        cv_layout.addLayout(btn_row)
        layout.addWidget(self._cv_panel)

        # Simulation Control Panel
        self._gen_panel = QFrame()
        self._gen_panel.setStyleSheet(
            f"QFrame {{ background-color: {Colors.TEAL_LIGHT}; border: 1px solid {Colors.TEAL_BORDER}; border-radius: 10px; }}"
        )
        gp_layout = QHBoxLayout(self._gen_panel)
        gp_layout.setContentsMargins(16, 12, 16, 12)
        gp_layout.setSpacing(12)

        gp_lbl = QLabel(
            "Simple Stream Generator is active (15 Scenes/sec). "
            "Use 'Edit Configuration' below to inspect the live simulation stream and mark 2D floor & table boxes."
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

    def _build_configured_preview_section(self) -> None:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        hdr = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("2. Configured Camera View & 2D Floor Map")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;")
        sub = QLabel(
            "Compact read-only preview of the active camera stream, configured 2D mapping points, and table boxes. "
            "Click 'Edit Configuration' to open the large live editor."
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

        # Split: Left (Small Configured Stream Preview + Edit Configuration button) | Right (2D Floor Map)
        split = QHBoxLayout()
        split.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(12)

        self._preview_canvas = _CameraStreamCanvas(interactive=False, parent=self)
        self._preview_canvas.setFixedHeight(220)
        preview_row.addWidget(self._preview_canvas, stretch=1)

        action_col = QVBoxLayout()
        action_col.setSpacing(8)
        self._edit_cfg_btn = QPushButton("Edit Configuration")
        self._edit_cfg_btn.setObjectName("PrimaryButton")
        self._edit_cfg_btn.setMinimumHeight(40)
        self._edit_cfg_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._edit_cfg_btn.clicked.connect(self.open_edit_configuration_dialog)
        action_col.addWidget(self._edit_cfg_btn)

        self._clear_tables_btn = QPushButton("Clear All Tables")
        self._clear_tables_btn.setObjectName("OutlineButton")
        self._clear_tables_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._clear_tables_btn.clicked.connect(self.clear_all_tables)
        action_col.addWidget(self._clear_tables_btn)

        self._summary_lbl = QLabel("2D Points: 0/4\nTables: 0 configured")
        self._summary_lbl.setWordWrap(True)
        self._summary_lbl.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 12px; "
            f"background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; "
            "border-radius: 8px; padding: 8px;"
        )
        action_col.addWidget(self._summary_lbl)
        action_col.addStretch(1)
        preview_row.addLayout(action_col)

        left_col.addLayout(preview_row)

        right_col = QVBoxLayout()
        right_col.setSpacing(6)
        preview_lbl = QLabel("Live 2D Floor Map Preview (Meters)")
        preview_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none;")
        right_col.addWidget(preview_lbl)

        self._map_preview = FloorMap2DWidget()
        self._map_preview.setMinimumHeight(220)
        right_col.addWidget(self._map_preview, stretch=1)

        split.addLayout(left_col, stretch=11)
        split.addLayout(right_col, stretch=9)
        layout.addLayout(split)

        self._root.addWidget(card)

    def _active_camera(self) -> dict:
        zones = self._config_data.setdefault("zones", [])
        if not zones:
            zones.append(
                {
                    "zone_id": 51,
                    "zone_name": "Main Hall",
                    "input_type": "RTSP Camera Stream",
                    "camera_ip": "192.168.1.100",
                    "camera_port": 554,
                    "stream": "stream1",
                    "tables": [],
                }
            )
            self._active_cam_idx = 0
        self._active_cam_idx = max(0, min(self._active_cam_idx, len(zones) - 1))
        return zones[self._active_cam_idx]

    def _active_stream_uri(self) -> str | None:
        if "Video" in self._input_type_combo.currentText():
            vp = self._video_path_edit.text().strip()
            return vp or None
        ip = self._ip_edit.text().strip()
        if not ip:
            return None
        user = self._user_edit.text().strip()
        pwd = self._pass_edit.text()
        port = self._port_spin.value()
        stream = self._stream_edit.text().strip() or "stream1"
        if user and pwd:
            return f"rtsp://{user}:{pwd}@{ip}:{port}/{stream}"
        return f"rtsp://{ip}:{port}/{stream}"

    def _refresh_camera_combo(self, select_idx: int | None = None) -> None:
        zones = self._config_data.get("zones") or []
        self._camera_combo.blockSignals(True)
        self._camera_combo.clear()
        for i, z in enumerate(zones):
            zid = z.get("zone_id", 51)
            zname = z.get("zone_name", "Main Hall")
            self._camera_combo.addItem(f"Cam {i + 1} — {zname} (Zone {zid})")
        if select_idx is not None and zones:
            self._active_cam_idx = max(0, min(select_idx, len(zones) - 1))
        if zones:
            self._camera_combo.setCurrentIndex(self._active_cam_idx)
        self._camera_combo.blockSignals(False)
        self._populate_active_camera_fields()

    def _on_add_camera(self) -> None:
        self._sync_fields_into_active_camera()
        zones = self._config_data.setdefault("zones", [])
        next_id = max([int(z.get("zone_id", 50)) for z in zones] + [50]) + 1
        zones.append(
            {
                "zone_id": next_id,
                "zone_name": "Terrace",
                "input_type": "RTSP Camera Stream",
                "camera_ip": f"192.168.1.{100 + len(zones)}",
                "camera_port": 554,
                "stream": "stream1",
                "tables": [],
            }
        )
        self._refresh_camera_combo(select_idx=len(zones) - 1)
        self._write_config_file()

    def _on_camera_selected(self, idx: int) -> None:
        if idx < 0 or idx == self._active_cam_idx:
            return
        self._sync_fields_into_active_camera()
        self._active_cam_idx = idx
        self._populate_active_camera_fields()

    def _populate_active_camera_fields(self) -> None:
        cam = self._active_camera()
        self._zone_spin.setValue(int(cam.get("zone_id", 51)))
        self._zone_name_combo.setCurrentText(str(cam.get("zone_name", "Main Hall")))
        self._input_type_combo.setCurrentText(str(cam.get("input_type", "RTSP Camera Stream")))
        self._ip_edit.setText(str(cam.get("camera_ip", "192.168.1.100")))
        self._port_spin.setValue(int(cam.get("camera_port", 554)))
        self._stream_edit.setText(str(cam.get("stream", "stream1")))
        self._video_path_edit.setText(str(cam.get("video_path", self._config_data.get("video_path", ""))))
        self._on_cv_input_type_changed(self._input_type_combo.currentText())

        cal = cam.get("calibration") or self._config_data.get("calibration") or {}
        pts = cal.get("camera_points") or []
        w_m = float(cal.get("floor_width_m", 8.0))
        h_m = float(cal.get("floor_height_m", 6.0))
        tables = cam.get("tables") or []

        self._preview_canvas.set_floor_points(pts)
        self._preview_canvas.set_tables(tables)

        if len(pts) >= 4:
            self.floor_mapper.calibrate(pts, w_m, h_m)
            self._cal_status_lbl.setText(f"● Calibrated ({w_m:.1f}m × {h_m:.1f}m)")
            self._cal_status_lbl.setStyleSheet(
                "background-color: #DCFCE7; color: #15803D; "
                "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 700; border: none;"
            )
            self._map_preview.set_floor_dimensions(w_m, h_m, calibrated=True)
        else:
            self.floor_mapper.H = None
            self.floor_mapper.camera_points = []
            self._cal_status_lbl.setText("Not Calibrated")
            self._cal_status_lbl.setStyleSheet(
                f"background-color: {Colors.AMBER_LIGHT}; color: {Colors.AMBER_TEXT}; "
                "border-radius: 8px; padding: 4px 10px; font-size: 11px; font-weight: 700; border: none;"
            )
            self._map_preview.set_floor_dimensions(w_m, h_m, calibrated=False)

        self._update_summary_and_preview_map()
        self._refresh_real_preview_snapshot()

    def _update_summary_and_preview_map(self) -> None:
        cam = self._active_camera()
        cal = cam.get("calibration") or {}
        pts = cal.get("camera_points") or self._preview_canvas.floor_points()
        w_m = float(cal.get("floor_width_m", self.floor_mapper.floor_width_m))
        h_m = float(cal.get("floor_height_m", self.floor_mapper.floor_height_m))
        tables = cam.get("tables") or []

        tbl_names = ", ".join(str(t.get("label", f"T{t.get('table_id', '')}")) for t in tables) or "None"
        self._summary_lbl.setText(
            f"2D Mapping: {len(pts)}/4 pts ({w_m:.1f}m × {h_m:.1f}m)\n"
            f"Tables ({len(tables)}): {tbl_names}"
        )

        # Render configured static tables onto 2D Floor Map even when no stream frames are arriving yet
        mapped_tables: list[MappedTable2D] = []
        if self.floor_mapper.is_calibrated():
            for idx, t in enumerate(tables):
                if not _is_ui_configured_table(t):
                    continue
                tid = _safe_table_id(t.get("table_id"), idx + 1)
                raw_poly = t.get("norm_polygon")
                if isinstance(raw_poly, list) and len(raw_poly) == 4:
                    nx, ny = t.get("norm_pos", [0.5, 0.5])
                    norm_poly = tuple((float(p[0]), float(p[1])) for p in raw_poly)
                else:
                    _, poly_norm, _, norm_center = _project_table_corners(self.floor_mapper, t["camera_points"])
                    nx, ny = norm_center
                    norm_poly = tuple((float(p[0]), float(p[1])) for p in poly_norm)
                mapped_tables.append(MappedTable2D(tid, float(nx), float(ny), 0, norm_polygon=norm_poly))
            self._map_preview.update_mapped_entities(mapped_tables, [], w_m, h_m)
        else:
            self._map_preview.update_mapped_entities([], [], w_m, h_m)
            self._map_preview.set_floor_dimensions(w_m, h_m, calibrated=False)
        self.mapped_entities_ready.emit(mapped_tables, [], w_m, h_m, [])

    def _refresh_real_preview_snapshot(self) -> None:
        """Grab a single snapshot frame if a local video file is selected in real-camera mode."""
        if self._source_mode != "cv_engine":
            self._preview_canvas.set_video_frame(None)
            return
        uri = self._active_stream_uri()
        if uri and not uri.lower().startswith("rtsp://") and Path(uri).exists():
            cap = cv2.VideoCapture(uri)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            cap.release()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                self._preview_canvas.set_video_frame(
                    QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                )
                return
        self._preview_canvas.set_video_frame(None)

    def open_edit_configuration_dialog(self) -> None:
        """Open the large live stream editor with 'Add 2D Mapping Points' and 'Add Table'."""
        self._sync_fields_into_active_camera()
        cam = self._active_camera()
        cal = cam.get("calibration") or {}
        pts = cal.get("camera_points") or self._preview_canvas.floor_points()
        w_m = float(cal.get("floor_width_m", self.floor_mapper.floor_width_m))
        h_m = float(cal.get("floor_height_m", self.floor_mapper.floor_height_m))
        tables = cam.get("tables") or []

        cam_title = self._camera_combo.currentText() or f"Cam {self._active_cam_idx + 1}"
        dlg = _EditConfigurationDialog(
            cam_title=cam_title,
            source_mode=self._source_mode,
            stream_uri=self._active_stream_uri(),
            floor_points=pts,
            floor_w_m=w_m,
            floor_h_m=h_m,
            tables=tables,
            initial_scene=self._last_scene,
            sim_generator=self._generator_window.generator if self._generator_window is not None else None,
            parent=self,
        )
        self._active_edit_dialog = dlg
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                new_pts, new_w, new_h, new_tables = dlg.result_config()
                self.apply_edited_configuration(new_pts, new_w, new_h, new_tables, save=True)
        finally:
            self._active_edit_dialog = None

    def clear_all_tables(self) -> None:
        """Delete all configured tables for the active camera and persist to config.json."""
        cam = self._active_camera()
        cam["tables"] = []
        self._write_config_file()
        self._populate_active_camera_fields()
        self.config_updated.emit()

    def apply_edited_configuration(
        self,
        floor_points: list[list[float]],
        floor_w_m: float,
        floor_h_m: float,
        tables: list[dict],
        save: bool = True,
    ) -> None:
        """Apply floor calibration and table polygons from Edit Configuration to the active camera."""
        cam = self._active_camera()
        if len(floor_points) >= 4:
            self.floor_mapper.calibrate(floor_points, floor_w_m, floor_h_m)
        else:
            self.floor_mapper.H = None
            self.floor_mapper.camera_points = [list(p) for p in floor_points]

        cam["calibration"] = {
            "camera_points": [list(p) for p in floor_points],
            "floor_width_m": float(floor_w_m),
            "floor_height_m": float(floor_h_m),
        }
        # Project each UI 4-point table into meters + normalized coordinates if calibrated
        processed_tables: list[dict] = []
        for idx, t in enumerate(tables):
            pts = t.get("camera_points") or []
            if len(pts) != 4:
                continue
            tid = _safe_table_id(t.get("table_id"), len(processed_tables) + 1)
            entry = {
                "table_id": tid,
                "label": str(t.get("label", f"Table {tid:02d}")),
                "camera_points": pts,
            }
            if self.floor_mapper.is_calibrated():
                poly_m, poly_norm, floor_center, norm_center = _project_table_corners(self.floor_mapper, pts)
                entry["floor_m"] = floor_center
                entry["norm_pos"] = norm_center
                entry["floor_polygon_m"] = poly_m
                entry["norm_polygon"] = poly_norm
            processed_tables.append(entry)

        cam["tables"] = processed_tables
        if len(floor_points) >= 4:
            self._config_data["calibration"] = copy.deepcopy(cam["calibration"])

        if save:
            self._write_config_file()

        self._populate_active_camera_fields()
        if save:
            self.config_updated.emit()

    def _on_scene_received(self, scene: Scene) -> None:
        """Receive 15 FPS Scene stream from Simulator (ignored when pipeline is in Live Stream mode)."""
        if self._source_mode != "simple_generator":
            return
        self._handle_active_scene(scene, is_simulator=True)

    def on_cv_scene_received(self, scene: Scene) -> None:
        """Receive live Scene stream from CV VisionEngine (ignored when pipeline is in Simulator mode)."""
        if self._source_mode != "cv_engine":
            return
        self._handle_active_scene(scene, is_simulator=False)

    def _handle_active_scene(self, scene: Scene, is_simulator: bool) -> None:
        """Project active pipeline Scene onto 2D Floor Map and forward to AnalyticsPipeline."""
        self._last_scene = scene
        self._preview_canvas.set_live_scene(scene)
        if self._active_edit_dialog is not None:
            self._active_edit_dialog.on_live_scene(scene)

        if is_simulator:
            self.generator_scene_ready.emit(scene)
        else:
            self.cv_scene_ready.emit(scene)

        if not self.floor_mapper.is_calibrated():
            return

        cam = self._active_camera()
        configured_tables = cam.get("tables") or []

        mapped_staff: list[MappedStaff2D] = []
        mapped_customers: list[MappedCustomer2D] = []
        for person in scene.get_persons():
            if isinstance(person, VStaff):
                xm, ym, nx, ny = self.floor_mapper.map_detection(
                    person.get_coordinates(),
                    person.get_dimensions(),
                    track_id=person.get_track_id(),
                    smooth=True,
                )
                mapped_staff.append(MappedStaff2D(person.get_staff_id(), xm, ym, nx, ny))
            else:
                xm, ym, nx, ny = self.floor_mapper.map_detection(
                    person.get_coordinates(),
                    person.get_dimensions(),
                    track_id=person.get_track_id(),
                    smooth=True,
                )
                mapped_customers.append(MappedCustomer2D(person.get_track_id(), xm, ym, nx, ny))

        # 2D Mapping shows ONLY 4-point tables defined via UI in config.json (never raw CV/Sim table boxes)
        mapped_tables: list[MappedTable2D] = []
        for idx, ct in enumerate(configured_tables):
            if not _is_ui_configured_table(ct):
                continue
            tid = _safe_table_id(ct.get("table_id"), idx + 1)
            raw_poly_norm = ct.get("norm_polygon")
            raw_poly_m = ct.get("floor_polygon_m")
            if isinstance(raw_poly_norm, list) and len(raw_poly_norm) == 4 and isinstance(raw_poly_m, list) and len(raw_poly_m) == 4:
                nx, ny = ct.get("norm_pos", [0.5, 0.5])
                xm, ym = ct.get("floor_m", [4.0, 3.0])
                poly_m = raw_poly_m
                norm_poly = tuple((float(p[0]), float(p[1])) for p in raw_poly_norm)
            else:
                poly_m, poly_norm, floor_center, norm_center = _project_table_corners(
                    self.floor_mapper, ct["camera_points"]
                )
                xm, ym = floor_center
                nx, ny = norm_center
                norm_poly = tuple((float(p[0]), float(p[1])) for p in poly_norm)

            xs_m = [float(p[0]) for p in poly_m]
            ys_m = [float(p[1]) for p in poly_m]
            min_x, max_x = min(xs_m), max(xs_m)
            min_y, max_y = min(ys_m), max(ys_m)
            occ = sum(
                1
                for c in mapped_customers
                if (
                    max(0.0, min_x - c.x_m, c.x_m - max_x) ** 2
                    + max(0.0, min_y - c.y_m, c.y_m - max_y) ** 2
                ) ** 0.5
                <= 0.65
            )
            mapped_tables.append(MappedTable2D(tid, float(nx), float(ny), occ, norm_polygon=norm_poly))

        self._map_preview.update_mapped_entities(
            mapped_tables,
            mapped_staff,
            self.floor_mapper.floor_width_m,
            self.floor_mapper.floor_height_m,
            customers=mapped_customers,
        )
        self.mapped_entities_ready.emit(
            mapped_tables,
            mapped_staff,
            self.floor_mapper.floor_width_m,
            self.floor_mapper.floor_height_m,
            mapped_customers,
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
            self._refresh_real_preview_snapshot()

    def _apply_source_mode(self, mode: str, open_generator: bool, persist: bool = True) -> None:
        self._source_mode = mode
        is_gen = mode == "simple_generator"

        self._radio_cv.blockSignals(True)
        self._radio_sim.blockSignals(True)
        self._radio_cv.setChecked(not is_gen)
        self._radio_sim.setChecked(is_gen)
        self._radio_cv.blockSignals(False)
        self._radio_sim.blockSignals(False)

        self._cv_tag.set_selected(not is_gen)
        self._gen_tag.set_selected(is_gen)
        self._cv_panel.setVisible(not is_gen)
        self._gen_panel.setVisible(is_gen)
        self._preview_canvas.set_source_mode(mode)
        self._preview_canvas.set_live_scene(None)

        if is_gen:
            self._active_pill.set_state("● Pipeline: Simulator (15 FPS)", True)
            if not self.floor_mapper.is_calibrated():
                pts = self._preview_canvas.auto_fill_generator_corners()
                self.apply_edited_configuration(
                    pts, 8.0, 6.0, self._active_camera().get("tables") or [], save=False
                )
            if open_generator:
                self.open_generator_window()
        else:
            self._active_pill.set_state("● Pipeline: Live Stream (CV Engine)", True)
            self._refresh_real_preview_snapshot()

        # Clear stale entities from the other pipeline on all 2D maps immediately
        self._update_summary_and_preview_map()

        if persist:
            self._config_data["stream_source"] = mode
            self._write_config_file()

        self.stream_source_changed.emit(mode)

    def open_generator_window(self) -> SimpleStreamGeneratorWindow:
        """Open (or focus) the secondary Simple Stream Generator GUI window."""
        if self._generator_window is None:
            self._generator_window = SimpleStreamGeneratorWindow()
            self._generator_window.scene_generated.connect(self._on_scene_received)
        self._preview_canvas.set_sim_generator(self._generator_window.generator)
        self._generator_window.show()
        self._generator_window.raise_()
        self._generator_window.activateWindow()
        return self._generator_window

    def source_mode(self) -> str:
        return self._source_mode

    def _sync_fields_into_active_camera(self) -> None:
        cam = self._active_camera()
        cam["zone_id"] = self._zone_spin.value()
        cam["zone_name"] = self._zone_name_combo.currentText().strip() or "Main Hall"
        cam["input_type"] = self._input_type_combo.currentText()
        cam["camera_ip"] = self._ip_edit.text().strip()
        cam["camera_port"] = self._port_spin.value()
        cam["stream"] = self._stream_edit.text().strip()
        vp = self._video_path_edit.text().strip()
        if vp:
            cam["video_path"] = vp
        else:
            cam.pop("video_path", None)

    def _load_config(self) -> None:
        if self._config_path.exists():
            try:
                self._config_data = json.loads(self._config_path.read_text(encoding="utf-8"))
            except Exception:
                self._config_data = {}

        if not self._config_data.get("zones"):
            self._config_data["zones"] = [
                {
                    "zone_id": 51,
                    "zone_name": "Main Hall",
                    "input_type": "RTSP Camera Stream",
                    "camera_ip": "192.168.1.100",
                    "camera_port": 554,
                    "stream": "stream1",
                    "tables": [],
                }
            ]
        # Backfill zone_name if absent in legacy config.json and keep only UI 4-point tables
        for idx, z in enumerate(self._config_data["zones"]):
            z.setdefault("zone_name", _APP_ZONE_NAMES[idx % len(_APP_ZONE_NAMES)])
            z["tables"] = [t for t in (z.get("tables") or []) if _is_ui_configured_table(t)]

        # Migrate top-level calibration into camera 0 if camera 0 doesn't have its own yet
        if "calibration" in self._config_data and "calibration" not in self._config_data["zones"][0]:
            self._config_data["zones"][0]["calibration"] = copy.deepcopy(self._config_data["calibration"])

        self._user_edit.setText(str(self._config_data.get("username", "admin")))
        self._pass_edit.setText(str(self._config_data.get("password", "password")))
        self._refresh_camera_combo(select_idx=0)

    def _write_config_file(self) -> None:
        self._config_data["username"] = self._user_edit.text().strip()
        self._config_data["password"] = self._pass_edit.text()
        self._config_data["stream_source"] = self._source_mode
        if self._video_path_edit.text().strip():
            self._config_data["video_path"] = self._video_path_edit.text().strip()
        self._config_path.write_text(json.dumps(self._config_data, indent=4), encoding="utf-8")

    def _on_save_camera_clicked(self) -> None:
        self._sync_fields_into_active_camera()
        self._refresh_camera_combo(select_idx=self._active_cam_idx)
        self._write_config_file()
        self.config_updated.emit()
        QMessageBox.information(self, "Settings Saved", f"Configuration saved to:\n{self._config_path}")
