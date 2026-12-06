"""Interactive 2D Restaurant Live Floor Map widget for the Overview page."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ui.data_models import StaffFloorMarker, TableState, TableStatus
from ui.theme import Colors


class LiveFloorMapWidget(QWidget):
    """Custom QPainter 2D floor plan displaying interactive tables and staff positions."""

    table_selected = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tables: list[TableState] = []
        self._staff: list[StaffFloorMarker] = []
        self._selected_table_id: int = 7
        self._hovered_table_id: int | None = None
        self._table_rects: dict[int, QRectF] = {}
        self._staff_centers: list[tuple[StaffFloorMarker, QPointF]] = []

        self.setMouseTracking(True)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setMinimumWidth(0)
        self.setMinimumHeight(250)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_scene_state(
        self,
        tables: list[TableState],
        staff: list[StaffFloorMarker],
        selected_table_id: int,
    ) -> None:
        """Update rendered table states, staff markers, and selected table highlight."""
        self._tables = list(tables)
        self._staff = list(staff)
        self._selected_table_id = selected_table_id
        self.update()

    def set_selected_table(self, table_id: int) -> None:
        """Highlight ``table_id`` on the floor map."""
        self._selected_table_id = table_id
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered_table_id = None
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()

        # Check staff badges first (rendered above floor)
        for member, center in self._staff_centers:
            dx = pos.x() - center.x()
            dy = pos.y() - center.y()
            if dx * dx + dy * dy <= 14.0 * 14.0:
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"{member.name} ({member.staff_id}) · {member.role}",
                    self,
                )
                if self._hovered_table_id is not None:
                    self._hovered_table_id = None
                    self.update()
                return

        hovered = None
        for table_id, rect in self._table_rects.items():
            if rect.adjusted(-4, -4, 4, 4).contains(pos):
                hovered = table_id
                break

        if hovered != self._hovered_table_id:
            self._hovered_table_id = hovered
            self.update()

        if hovered is not None:
            table = next((t for t in self._tables if t.table_id == hovered), None)
            if table is not None:
                status_label = {
                    TableStatus.OCCUPIED: f"Occupied · {table.guests}/{table.seats} guests",
                    TableStatus.AVAILABLE: f"Available · {table.seats} seats",
                    TableStatus.NEEDS_ATTENTION: (
                        f"Needs Attention · {table.last_service_minutes_ago or 0} min without visit"
                    ),
                }[table.status]
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"Table {table.label} — {status_label}",
                    self,
                )
        else:
            QToolTip.hideText()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            for table_id, rect in self._table_rects.items():
                if rect.adjusted(-4, -4, 4, 4).contains(pos):
                    self._selected_table_id = table_id
                    self.update()
                    self.table_selected.emit(table_id)
                    break
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer = QRectF(2.0, 2.0, max(120.0, self.width() - 4.0), max(120.0, self.height() - 4.0))

        # Outer dark frame clipping rounded floor plan
        clip_path = QPainterPath()
        clip_path.addRoundedRect(outer, 10.0, 10.0)
        painter.setClipPath(clip_path)

        # Warm wood dining floor base
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(Colors.FLOOR_WOOD))
        painter.drawRect(outer)

        # Subtle wood-plank horizontal lines
        plank_pen = QPen(QColor("#E5DACB"), 1.0)
        painter.setPen(plank_pen)
        y = outer.top() + 18.0
        while y < outer.bottom():
            painter.drawLine(QPointF(outer.left(), y), QPointF(outer.right(), y))
            y += 18.0

        # Right-side Kitchen bay
        kitchen_w = max(72.0, outer.width() * 0.145)
        kitchen_rect = QRectF(outer.right() - kitchen_w, outer.top(), kitchen_w, outer.height())
        painter.setPen(QPen(QColor(Colors.FLOOR_WALL), 2.0))
        painter.setBrush(QColor("#E2E8F0"))
        painter.drawRect(kitchen_rect)

        # Kitchen fixtures + label
        painter.setPen(QPen(QColor("#94A3B8"), 1.0))
        painter.setBrush(QColor("#CBD5E1"))
        painter.drawRoundedRect(
            QRectF(kitchen_rect.right() - 28.0, kitchen_rect.top() + 14.0, 20.0, 56.0), 3.0, 3.0
        )
        painter.drawRoundedRect(
            QRectF(kitchen_rect.right() - 28.0, kitchen_rect.bottom() - 78.0, 20.0, 62.0), 3.0, 3.0
        )
        painter.setPen(QColor("#334155"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        painter.drawText(kitchen_rect, Qt.AlignmentFlag.AlignCenter, "KITCHEN")

        # Main dining zone bounds (left of kitchen)
        dining = QRectF(
            outer.left() + 8.0,
            outer.top() + 8.0,
            outer.width() - kitchen_w - 16.0,
            outer.height() - 16.0,
        )

        # Bottom Service Counter
        counter_w = dining.width() * 0.44
        counter_h = 26.0
        counter_rect = QRectF(
            dining.left() + dining.width() * 0.30,
            dining.bottom() - counter_h - 4.0,
            counter_w,
            counter_h,
        )
        painter.setPen(QPen(QColor("#94A3B8"), 1.2))
        painter.setBrush(QColor("#F8FAFC"))
        painter.drawRoundedRect(counter_rect, 4.0, 4.0)
        painter.setPen(QColor("#475569"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(counter_rect, Qt.AlignmentFlag.AlignCenter, "SERVICE COUNTER")

        # Entry doorway indicator at bottom-left
        entry_rect = QRectF(dining.left() + 18.0, dining.bottom() - 24.0, 74.0, 22.0)
        painter.setPen(QPen(QColor("#475569"), 1.2))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRoundedRect(entry_rect, 4.0, 4.0)
        painter.setPen(QColor("#0F172A"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(entry_rect, Qt.AlignmentFlag.AlignCenter, "↑ ENTRY")

        # Subtle botanical corner accents matching mockup feel
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#4D7C0F"))
        for px, py in (
            (dining.left() + 14.0, dining.top() + 14.0),
            (dining.right() - 18.0, dining.top() + 14.0),
            (dining.left() + 14.0, dining.bottom() - 48.0),
        ):
            painter.drawEllipse(QPointF(px, py), 9.0, 9.0)
            painter.setBrush(QColor("#84CC16"))
            painter.drawEllipse(QPointF(px - 2.0, py - 2.0), 5.0, 5.0)
            painter.setBrush(QColor("#4D7C0F"))

        # Tables grid area (3 rows x 6 cols)
        grid_rect = QRectF(
            dining.left() + 34.0,
            dining.top() + 16.0,
            dining.width() - 52.0,
            dining.height() - 62.0,
        )
        rows = 3
        cols = 6
        cell_w = grid_rect.width() / cols
        cell_h = grid_rect.height() / rows
        table_w = min(68.0, cell_w * 0.64)
        table_h = min(40.0, cell_h * 0.54)

        self._table_rects.clear()
        for table in self._tables:
            cx = grid_rect.left() + (table.col + 0.5) * cell_w
            cy = grid_rect.top() + (table.row + 0.5) * cell_h
            trect = QRectF(cx - table_w / 2.0, cy - table_h / 2.0, table_w, table_h)
            self._table_rects[table.table_id] = trect

            self._draw_table(painter, table, trect)

        # Staff circular badges projected onto dining area
        self._staff_centers.clear()
        for member in self._staff:
            sx = dining.left() + member.norm_x * dining.width()
            sy = dining.top() + member.norm_y * dining.height()
            center = QPointF(sx, sy)
            self._staff_centers.append((member, center))
            self._draw_staff_marker(painter, member.initials, center)

        # Perimeter border
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(Colors.FLOOR_WALL), 3.0))
        painter.drawRoundedRect(outer, 10.0, 10.0)
        painter.end()

    def _draw_table(self, painter: QPainter, table: TableState, rect: QRectF) -> None:
        if table.status == TableStatus.OCCUPIED:
            fill = QColor("#2BB89A")
            chair_fill = QColor("#0F766E")
            text_color = QColor("#FFFFFF")
        elif table.status == TableStatus.NEEDS_ATTENTION:
            fill = QColor(Colors.AMBER_FILL)
            chair_fill = QColor("#B45309")
            text_color = QColor(Colors.TEXT_PRIMARY)
        else:
            fill = QColor("#E2E8F0")
            chair_fill = QColor("#CBD5E1")
            text_color = QColor("#334155")

        is_selected = table.table_id == self._selected_table_id
        is_hovered = table.table_id == self._hovered_table_id

        # Chairs (top and bottom pairs; 2-seat tables get 1 chair top/bottom)
        chair_w, chair_h = 13.0, 7.0
        offsets = (-rect.width() * 0.22, rect.width() * 0.22) if table.seats >= 4 else (0.0,)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(chair_fill)
        for dx in offsets:
            cx = rect.center().x() + dx - chair_w / 2.0
            painter.drawRoundedRect(QRectF(cx, rect.top() - chair_h - 2.0, chair_w, chair_h), 3.0, 3.0)
            painter.drawRoundedRect(QRectF(cx, rect.bottom() + 2.0, chair_w, chair_h), 3.0, 3.0)

        # Selection glow ring
        if is_selected:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#14B8A6"), 2.8))
            painter.drawRoundedRect(rect.adjusted(-4.0, -4.0, 4.0, 4.0), 9.0, 9.0)
        elif is_hovered:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(Colors.TEXT_SECONDARY), 1.6))
            painter.drawRoundedRect(rect.adjusted(-2.5, -2.5, 2.5, 2.5), 8.0, 8.0)

        # Tabletop
        painter.setPen(QPen(QColor("#FFFFFF") if is_selected else QColor(0, 0, 0, 28), 1.0))
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 7.0, 7.0)

        # Table number label
        painter.setPen(text_color)
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, table.label)

    def _draw_staff_marker(self, painter: QPainter, initials: str, center: QPointF) -> None:
        r = 12.5
        painter.setPen(QPen(QColor("#FFFFFF"), 2.0))
        painter.setBrush(QColor(Colors.BLUE))
        painter.drawEllipse(center, r, r)
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(
            QRectF(center.x() - r, center.y() - r, 2 * r, 2 * r),
            Qt.AlignmentFlag.AlignCenter,
            initials,
        )
