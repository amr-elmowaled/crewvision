"""Interactive GUI window for the 15 FPS Simple Stream Generator (2D CV-style detections)."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.theme import APP_STYLESHEET, Colors
from ui.widgets.cards import CardFrame, CleanComboBox, StatusPill
from vision.simple_stream_generator import Entity3D, SimpleStreamGenerator
from vision.vision_objects import Scene, VPerson, VStaff


class _GeneratorCanvasWidget(QWidget):
    """Interactive 800x450 CCTV frame rendering flat 2D pixel bounding boxes like CV output."""

    box_moved = pyqtSignal()

    def __init__(self, generator: SimpleStreamGenerator, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._gen = generator
        self._drag_target: tuple[str, int] | None = None
        self._drag_offset_m = (0.0, 0.0)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))

    def _frame_transform(self) -> tuple[QRectF, float]:
        fw, fh = float(self._gen.FRAME_WIDTH), float(self._gen.FRAME_HEIGHT)
        avail_w = max(200.0, self.width() - 16.0)
        avail_h = max(120.0, self.height() - 16.0)
        scale = min(avail_w / fw, avail_h / fh)
        w, h = fw * scale, fh * scale
        ox = (self.width() - w) / 2.0
        oy = (self.height() - h) / 2.0
        return QRectF(ox, oy, w, h), scale

    def _pt_to_canvas(self, u: float, v: float, origin: QRectF, scale: float) -> QPointF:
        return QPointF(origin.left() + u * scale, origin.top() + v * scale)

    def _box_to_canvas(self, bx: float, by: float, bw: float, bh: float, origin: QRectF, scale: float) -> QRectF:
        return QRectF(origin.left() + bx * scale, origin.top() + by * scale, bw * scale, bh * scale)

    def _canvas_to_frame(self, pt: QPointF, origin: QRectF, scale: float) -> tuple[float, float]:
        return (pt.x() - origin.left()) / scale, (pt.y() - origin.top()) / scale

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            origin, scale = self._frame_transform()
            u, v = self._canvas_to_frame(event.position(), origin, scale)
            mx, my = self._gen.camera.unproject_floor_pixel(u, v)

            for idx, st in enumerate(self._gen.staff):
                _, (bx, by, bw, bh) = self._gen.camera.project_box_3d(st)
                if QRectF(bx, by, bw, bh).contains(QPointF(u, v)):
                    self._drag_target = ("staff", idx)
                    self._drag_offset_m = (st.x_m - mx, st.y_m - my)
                    self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
                    return

            for idx, tbl in enumerate(self._gen.tables):
                _, (bx, by, bw, bh) = self._gen.camera.project_box_3d(tbl)
                if QRectF(bx, by, bw, bh).contains(QPointF(u, v)):
                    self._drag_target = ("table", idx)
                    self._drag_offset_m = (tbl.x_m - mx, tbl.y_m - my)
                    self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_target is not None:
            origin, scale = self._frame_transform()
            u, v = self._canvas_to_frame(event.position(), origin, scale)
            mx, my = self._gen.camera.unproject_floor_pixel(u, v)
            nx = mx + self._drag_offset_m[0]
            ny = my + self._drag_offset_m[1]

            fw_m = self._gen.camera.floor_w_m
            fd_m = self._gen.camera.floor_d_m
            kind, idx = self._drag_target

            if kind == "staff":
                st = self._gen.staff[idx]
                st.x_m = max(0.3, min(fw_m - 0.3, nx))
                st.y_m = max(0.3, min(fd_m - 0.3, ny))
                if self._gen.scenario() != "manual":
                    self._gen.set_scenario("manual")
            else:
                tbl = self._gen.tables[idx]
                old_x, old_y = tbl.x_m, tbl.y_m
                tbl.x_m = max(0.7, min(fw_m - 0.7, nx))
                tbl.y_m = max(0.6, min(fd_m - 0.6, ny))
                dx, dy = tbl.x_m - old_x, tbl.y_m - old_y
                for cust in self._gen.customers:
                    if cust.track_id in tbl.occupants:
                        cust.x_m += dx
                        cust.y_m += dy

            self.box_moved.emit()
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_target is not None:
            self._drag_target = None
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        origin, scale = self._frame_transform()
        cam = self._gen.camera

        # Camera viewport background
        painter.setPen(QPen(QColor("#334155"), 2.0))
        painter.setBrush(QColor("#0B1220"))
        painter.drawRoundedRect(origin, 10.0, 10.0)
        painter.setClipRect(origin)

        # Perspective restaurant floor area in camera image (visual reference only)
        fw_m, fd_m = cam.floor_w_m, cam.floor_d_m
        floor_corners = [
            cam.project_point(0.0, 0.0, 0.0),
            cam.project_point(fw_m, 0.0, 0.0),
            cam.project_point(fw_m, fd_m, 0.0),
            cam.project_point(0.0, fd_m, 0.0),
        ]
        floor_poly = QPolygonF([self._pt_to_canvas(u, v, origin, scale) for u, v in floor_corners])
        painter.setPen(QPen(QColor("#334155"), 1.5))
        painter.setBrush(QColor("#162033"))
        painter.drawPolygon(floor_poly)

        # Subtle perspective floor lines
        painter.setPen(QPen(QColor(148, 163, 184, 35), 1.0))
        for xm in range(1, int(fw_m)):
            p1 = self._pt_to_canvas(*cam.project_point(float(xm), 0.0, 0.0), origin, scale)
            p2 = self._pt_to_canvas(*cam.project_point(float(xm), fd_m, 0.0), origin, scale)
            painter.drawLine(p1, p2)
        for ym in range(1, int(fd_m)):
            p1 = self._pt_to_canvas(*cam.project_point(0.0, float(ym), 0.0), origin, scale)
            p2 = self._pt_to_canvas(*cam.project_point(fw_m, float(ym), 0.0), origin, scale)
            painter.drawLine(p1, p2)

        # Depth-sort entities back-to-front for natural occlusion overlap
        draw_items: list[tuple[str, Entity3D, int]] = []
        for i, c in enumerate(self._gen.customers):
            draw_items.append(("customer", c, i))
        for i, t in enumerate(self._gen.tables):
            draw_items.append(("table", t, i))
        for i, s in enumerate(self._gen.staff):
            draw_items.append(("staff", s, i))
        draw_items.sort(key=lambda item: item[1].y_m, reverse=True)

        # Render ONLY flat 2D pixel bounding boxes matching real CV model output
        for kind, entity, idx in draw_items:
            _, (bx, by, bw, bh) = cam.project_box_3d(entity)
            px, py, pw, ph = int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))
            bbox_rect = self._box_to_canvas(px, py, pw, ph, origin, scale)

            if kind == "customer":
                painter.setPen(QPen(QColor("#94A3B8"), 1.6, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(148, 163, 184, 42))
                painter.drawRoundedRect(bbox_rect, 4.0, 4.0)
                painter.setPen(QColor("#E2E8F0"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
                painter.drawText(
                    QRectF(bbox_rect.left(), bbox_rect.top() - 16.0, 120.0, 15.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                    f"VPerson id={entity.track_id}",
                )
            elif kind == "table":
                painter.setPen(QPen(QColor("#F59E0B"), 2.2))
                painter.setBrush(QColor(245, 158, 11, 55))
                painter.drawRoundedRect(bbox_rect, 5.0, 5.0)
                occ = len(entity.occupants)
                painter.setPen(QColor("#FDE68A"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(
                    bbox_rect,
                    Qt.AlignmentFlag.AlignCenter,
                    f"{entity.label}\nocc={occ} · [{px},{py},{pw},{ph}]",
                )
            else:
                stroke_col = QColor("#14B8A6") if idx == 0 else QColor("#3B82F6")
                fill_col = QColor(20, 184, 166, 55) if idx == 0 else QColor(59, 130, 246, 55)
                painter.setPen(QPen(stroke_col, 2.2))
                painter.setBrush(fill_col)
                painter.drawRoundedRect(bbox_rect, 4.0, 4.0)

                painter.setPen(QColor("#FFFFFF"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(
                    QRectF(bbox_rect.left(), bbox_rect.top() - 17.0, 180.0, 16.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                    f"{entity.entity_id} [{px},{py},{pw},{ph}]",
                )

        # Camera header badge
        painter.setPen(QColor("#94A3B8"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(origin.left() + 12.0, origin.top() + 8.0, 420.0, 20.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Simulated CV Output · Camera 01 ({self._gen.FRAME_WIDTH}×{self._gen.FRAME_HEIGHT} px)",
        )
        painter.end()


class SimpleStreamGeneratorWindow(QMainWindow):
    """Dedicated secondary GUI window emitting 15 Scenes/sec of 2D pixel CV detections."""

    scene_generated = pyqtSignal(object)

    def __init__(self, generator: SimpleStreamGenerator | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("CrewVision — Simple Stream Generator (2D Pixel Detections · 15 FPS)")
        self.setStyleSheet(APP_STYLESHEET)
        self.resize(920, 630)

        self.generator = generator or SimpleStreamGenerator(fps=15)

        central = QWidget()
        central.setObjectName("MainCanvas")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Simple Stream Generator (CV Pixel Detections)")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 18px; font-weight: 700;")
        sub = QLabel("Emits 2D pixel [x, y, w, h] Scene objects · Right Table: 2 persons | Left Table: 1 person | 2 Staff")
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px;")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col)
        header.addStretch(1)

        self._fps_pill = StatusPill("● 15 FPS Active", active=True)
        self._fps_pill.clicked.connect(self._toggle_pause)
        header.addWidget(self._fps_pill)

        self._scenario_combo = CleanComboBox()
        self._scenario_combo.setMinimumWidth(165)
        self._scenario_combo.addItems(["Crossing Occlusion", "Turn-Back Occlusion", "Manual Drag Mode"])
        self._scenario_combo.currentTextChanged.connect(self._on_scenario_changed)
        header.addWidget(self._scenario_combo)

        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setObjectName("OutlineButton")
        self._pause_btn.clicked.connect(self._toggle_pause)
        header.addWidget(self._pause_btn)

        reset_btn = QPushButton("Reset")
        reset_btn.setObjectName("OutlineButton")
        reset_btn.clicked.connect(self._on_reset)
        header.addWidget(reset_btn)

        root.addLayout(header)

        canvas_card = CardFrame()
        cc_layout = QVBoxLayout(canvas_card)
        cc_layout.setContentsMargins(12, 12, 12, 12)
        self._canvas = _GeneratorCanvasWidget(self.generator)
        self._canvas.box_moved.connect(self._on_manual_drag)
        cc_layout.addWidget(self._canvas)
        root.addWidget(canvas_card, stretch=1)

        info_card = CardFrame()
        ic_layout = QHBoxLayout(info_card)
        ic_layout.setContentsMargins(14, 10, 14, 10)
        self._scene_lbl = QLabel("Waiting for first Scene...")
        self._scene_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; font-family: Consolas;")
        ic_layout.addWidget(self._scene_lbl, stretch=1)
        root.addWidget(info_card)

        self._timer = QTimer(self)
        self._timer.setInterval(int(round(1000.0 / self.generator.fps)))
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()
        self._on_tick()

    def _on_scenario_changed(self, label: str) -> None:
        mapping = {
            "Crossing Occlusion": "crossing",
            "Turn-Back Occlusion": "turn_back",
            "Manual Drag Mode": "manual",
        }
        self.generator.set_scenario(mapping.get(label, "crossing"))

    def _on_manual_drag(self) -> None:
        if self._scenario_combo.currentText() != "Manual Drag Mode":
            self._scenario_combo.blockSignals(True)
            self._scenario_combo.setCurrentText("Manual Drag Mode")
            self._scenario_combo.blockSignals(False)

    def _toggle_pause(self) -> None:
        if self.generator.is_paused():
            self.generator.resume_streaming()
            self._pause_btn.setText("Pause")
            self._fps_pill.set_state(f"● {self.generator.fps} FPS Active", True)
        else:
            self.generator.pause_streaming()
            self._pause_btn.setText("Resume")
            self._fps_pill.set_state("● Paused", False)

    def _on_reset(self) -> None:
        self.generator.reset_scene()
        self._canvas.update()
        self._update_scene_label(self.generator.latest_scene())

    def _on_tick(self) -> None:
        scene = self.generator.step()
        self._canvas.update()
        self._update_scene_label(scene)
        self.scene_generated.emit(scene)

    def _update_scene_label(self, scene: Scene | None) -> None:
        if scene is None:
            return
        persons = scene.get_persons()
        staff = [p for p in persons if isinstance(p, VStaff)]
        customers = [p for p in persons if isinstance(p, VPerson) and not isinstance(p, VStaff)]
        tables = scene.get_tables()
        staff_summary = " | ".join(
            f"{s.get_staff_id()} px:{s.get_coordinates()}+{s.get_dimensions()}" for s in staff
        )
        self._scene_lbl.setText(
            f"Scene #{self.generator.frame_count()} @ {self.generator.fps} FPS | "
            f"Tables:{len(tables)} Cust:{len(customers)} | {staff_summary}"
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().closeEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        if not self._timer.isActive():
            self._timer.start()
        super().showEvent(event)
