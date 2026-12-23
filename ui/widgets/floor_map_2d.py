"""Reusable top-down 2D Floor Map widget driven by calibrated FloorMapper coordinates."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ui.theme import Colors


@dataclass(frozen=True)
class MappedTable2D:
    table_id: int
    norm_x: float
    norm_y: float
    occupants_count: int
    norm_polygon: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class MappedStaff2D:
    staff_id: str
    x_m: float
    y_m: float
    norm_x: float
    norm_y: float


@dataclass(frozen=True)
class MappedCustomer2D:
    track_id: int
    x_m: float
    y_m: float
    norm_x: float
    norm_y: float


class FloorMap2DWidget(QWidget):
    """Top-down 2D floor plan displaying calibrated meter grid, configured tables, customers, and staff."""

    table_selected = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None, show_table_icons: bool = False) -> None:
        super().__init__(parent)
        self._width_m = 8.0
        self._height_m = 6.0
        self._tables: list[MappedTable2D] = []
        self._staff: list[MappedStaff2D] = []
        self._customers: list[MappedCustomer2D] = []
        self._calibrated = False
        self._show_table_icons = show_table_icons
        self._selected_table_id: int | None = None
        self._hovered_table_id: int | None = None
        self._table_statuses: dict[int, str] = {}  # table_id -> "available" | "occupied" | "needs_attention"
        self._table_hit_rects: dict[int, QRectF] = {}

        self.setMinimumSize(220, 155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        if show_table_icons:
            self.setMouseTracking(True)

    def set_floor_dimensions(self, width_m: float, height_m: float, calibrated: bool = True) -> None:
        self._width_m = max(0.5, width_m)
        self._height_m = max(0.5, height_m)
        self._calibrated = calibrated
        self.update()

    def set_selected_table(self, table_id: int | None) -> None:
        self._selected_table_id = table_id
        self.update()

    def set_table_statuses(self, statuses: dict[int, str]) -> None:
        self._table_statuses = dict(statuses)
        self.update()

    def update_mapped_entities(
        self,
        tables: list[MappedTable2D],
        staff: list[MappedStaff2D],
        width_m: float | None = None,
        height_m: float | None = None,
        customers: list[MappedCustomer2D] | None = None,
    ) -> None:
        if width_m is not None:
            self._width_m = max(0.5, width_m)
        if height_m is not None:
            self._height_m = max(0.5, height_m)
        self._calibrated = True
        self._tables = list(tables)
        self._staff = list(staff)
        self._customers = list(customers) if customers is not None else []
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._show_table_icons:
            pos = event.position()
            hovered: int | None = None
            for tid, rect in self._table_hit_rects.items():
                if rect.contains(pos):
                    hovered = tid
                    break
            if hovered != self._hovered_table_id:
                self._hovered_table_id = hovered
                self.setCursor(
                    QCursor(Qt.CursorShape.PointingHandCursor if hovered is not None else Qt.CursorShape.ArrowCursor)
                )
                self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._show_table_icons and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            for tid, rect in self._table_hit_rects.items():
                if rect.contains(pos):
                    self._selected_table_id = tid
                    self.update()
                    self.table_selected.emit(tid)
                    break
        super().mouseReleaseEvent(event)

    def _table_colors(self, tbl: MappedTable2D) -> tuple[QColor, QColor, QColor]:
        """Return (fill, border, text) colors based on debounced status or raw occupant count."""
        status = self._table_statuses.get(tbl.table_id)
        if status == "needs_attention":
            return QColor("#F59E0B"), QColor("#B45309"), QColor("#FFFFFF")
        if status == "occupied" or (status is None and tbl.occupants_count > 0):
            return QColor("#2BB89A"), QColor("#0F766E"), QColor("#FFFFFF")
        return QColor("#E2E8F0"), QColor("#94A3B8"), QColor("#334155")

    def _paint_table_icon(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        tbl: MappedTable2D,
        fill: QColor,
        border: QColor,
        text_col: QColor,
        is_selected: bool,
        is_hovered: bool,
        scale: float = 55.0,
    ) -> QRectF:
        """Draw a top-down dining table icon (chairs + rounded tabletop + label/guests) scaled to map size."""
        tw = max(44.0, min(72.0, scale * 0.90))
        th = max(30.0, min(48.0, scale * 0.60))
        table_rect = QRectF(cx - tw / 2.0, cy - th / 2.0, tw, th)
        hit_rect = table_rect.adjusted(-12.0, -12.0, 12.0, 12.0)

        # Selection or hover halo
        if is_selected or is_hovered:
            halo_col = QColor(Colors.TEAL) if is_selected else QColor("#64748B")
            painter.setPen(QPen(halo_col, 2.4 if is_selected else 1.5))
            painter.setBrush(QColor(halo_col.red(), halo_col.green(), halo_col.blue(), 34))
            painter.drawRoundedRect(hit_rect, 11.0, 11.0)

        # Top-down chair shapes around the tabletop
        chair_fill = QColor("#CBD5E1") if tbl.occupants_count == 0 else QColor(fill.red(), fill.green(), fill.blue(), 195)
        painter.setPen(QPen(border, 1.2))
        painter.setBrush(chair_fill)
        cw = max(12.0, tw * 0.28)
        ch = max(5.5, th * 0.19)
        gap = 2.5
        for dx in (-tw * 0.23, tw * 0.23):
            painter.drawRoundedRect(QRectF(cx + dx - cw / 2.0, table_rect.top() - ch - gap, cw, ch), 2.5, 2.5)
            painter.drawRoundedRect(QRectF(cx + dx - cw / 2.0, table_rect.bottom() + gap, cw, ch), 2.5, 2.5)
        painter.drawRoundedRect(QRectF(table_rect.left() - ch - gap, cy - cw / 2.0, ch, cw), 2.5, 2.5)
        painter.drawRoundedRect(QRectF(table_rect.right() + gap, cy - cw / 2.0, ch, cw), 2.5, 2.5)

        # Tabletop surface
        painter.setPen(QPen(border, 2.0))
        painter.setBrush(fill)
        painter.drawRoundedRect(table_rect, 7.0, 7.0)

        # Table code + guest count inside tabletop
        painter.setPen(text_col)
        painter.setFont(QFont("Segoe UI", 9 if tw >= 54.0 else 8, QFont.Weight.Bold))
        txt = f"T{tbl.table_id:02d}" if tbl.occupants_count == 0 else f"T{tbl.table_id:02d}·{tbl.occupants_count}"
        painter.drawText(table_rect, Qt.AlignmentFlag.AlignCenter, txt)

        return hit_rect

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pad = 10.0
        avail_w = max(80.0, self.width() - 2 * pad)
        avail_h = max(60.0, self.height() - 2 * pad)
        scale = min(avail_w / self._width_m, avail_h / self._height_m)
        fw, fh = self._width_m * scale, self._height_m * scale
        ox = (self.width() - fw) / 2.0
        oy = (self.height() - fh) / 2.0
        floor_rect = QRectF(ox, oy, fw, fh)

        # Floor background
        painter.setPen(QPen(QColor(Colors.BORDER_STRONG), 1.8))
        painter.setBrush(QColor(Colors.FLOOR_WOOD))
        painter.drawRoundedRect(floor_rect, 8.0, 8.0)

        # 1-meter gridlines
        painter.setPen(QPen(QColor("#DDD2C2"), 1.0))
        for xm in range(1, int(self._width_m)):
            x = floor_rect.left() + xm * scale
            painter.drawLine(QPointF(x, floor_rect.top()), QPointF(x, floor_rect.bottom()))
        for ym in range(1, int(self._height_m)):
            y = floor_rect.top() + ym * scale
            painter.drawLine(QPointF(floor_rect.left(), y), QPointF(floor_rect.right(), y))

        if not self._calibrated:
            painter.setPen(QColor(Colors.TEXT_MUTED))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Medium))
            painter.drawText(
                floor_rect,
                Qt.AlignmentFlag.AlignCenter,
                "Calibrate 4 floor points in Settings\nand start Simple Stream Generator",
            )
            painter.end()
            return

        # Tables
        self._table_hit_rects.clear()
        tbl_w = max(36.0, min(64.0, fw * 0.16))
        tbl_h = max(24.0, min(42.0, fh * 0.15))
        for tbl in self._tables:
            fill, border, text_col = self._table_colors(tbl)
            is_selected = tbl.table_id == self._selected_table_id
            is_hovered = tbl.table_id == self._hovered_table_id

            if tbl.norm_polygon and len(tbl.norm_polygon) >= 3:
                poly_pts = [
                    QPointF(floor_rect.left() + nx * fw, floor_rect.top() + ny * fh)
                    for nx, ny in tbl.norm_polygon
                ]
                cx = sum(p.x() for p in poly_pts) / len(poly_pts)
                cy = sum(p.y() for p in poly_pts) / len(poly_pts)
                if self._show_table_icons:
                    # Subtle floor footprint behind the dining table icon
                    painter.setPen(QPen(QColor(border.red(), border.green(), border.blue(), 110), 1.0, Qt.PenStyle.DashLine))
                    painter.setBrush(QColor(fill.red(), fill.green(), fill.blue(), 38))
                    painter.drawPolygon(QPolygonF(poly_pts))
                    hit = self._paint_table_icon(painter, cx, cy, tbl, fill, border, text_col, is_selected, is_hovered, scale)
                    self._table_hit_rects[tbl.table_id] = hit
                else:
                    painter.setPen(QPen(border, 1.6))
                    painter.setBrush(fill)
                    painter.drawPolygon(QPolygonF(poly_pts))
                    label_rect = QRectF(cx - 32.0, cy - 11.0, 64.0, 22.0)
                    painter.setPen(text_col)
                    painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                    painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, f"T{tbl.table_id:02d} ({tbl.occupants_count})")
                    self._table_hit_rects[tbl.table_id] = QPolygonF(poly_pts).boundingRect()
            else:
                cx = floor_rect.left() + tbl.norm_x * fw
                cy = floor_rect.top() + tbl.norm_y * fh
                if self._show_table_icons:
                    hit = self._paint_table_icon(painter, cx, cy, tbl, fill, border, text_col, is_selected, is_hovered, scale)
                    self._table_hit_rects[tbl.table_id] = hit
                else:
                    label_rect = QRectF(cx - tbl_w / 2.0, cy - tbl_h / 2.0, tbl_w, tbl_h)
                    painter.setPen(QPen(border, 1.6))
                    painter.setBrush(fill)
                    painter.drawRoundedRect(label_rect, 6.0, 6.0)
                    painter.setPen(text_col)
                    painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                    painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, f"T{tbl.table_id:02d} ({tbl.occupants_count})")
                    self._table_hit_rects[tbl.table_id] = label_rect

        # Customers (dots)
        for cust in self._customers:
            cx = floor_rect.left() + cust.norm_x * fw
            cy = floor_rect.top() + cust.norm_y * fh
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QColor("#A855F7"))
            painter.drawEllipse(QPointF(cx, cy), 6.5, 6.5)

        # Staff markers
        for idx, st in enumerate(self._staff):
            sx = floor_rect.left() + st.norm_x * fw
            sy = floor_rect.top() + st.norm_y * fh
            color = QColor(Colors.TEAL) if idx == 0 else QColor(Colors.BLUE)
            painter.setPen(QPen(QColor("#FFFFFF"), 2.0))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(sx, sy), 11.0, 11.0)

            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
            short = st.staff_id.replace("ST-00", "S")
            painter.drawText(QRectF(sx - 11.0, sy - 11.0, 22.0, 22.0), Qt.AlignmentFlag.AlignCenter, short)

            painter.setPen(QColor(Colors.TEXT_PRIMARY))
            painter.setFont(QFont("Segoe UI", 7, QFont.Weight.DemiBold))
            painter.drawText(QPointF(sx + 13.0, sy + 3.0), f"({st.x_m:.1f}m,{st.y_m:.1f}m)")

        # Dimensions badge
        painter.setPen(QColor(Colors.TEXT_MUTED))
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(
            floor_rect.adjusted(6, 4, -6, -4),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
            f"{self._width_m:.1f}m × {self._height_m:.1f}m",
        )
        painter.end()
