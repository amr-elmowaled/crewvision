"""Reusable top-down 2D Floor Map widget driven by calibrated FloorMapper coordinates."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._width_m = 8.0
        self._height_m = 6.0
        self._tables: list[MappedTable2D] = []
        self._staff: list[MappedStaff2D] = []
        self._customers: list[MappedCustomer2D] = []
        self._calibrated = False

        self.setMinimumSize(220, 155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_floor_dimensions(self, width_m: float, height_m: float, calibrated: bool = True) -> None:
        self._width_m = max(0.5, width_m)
        self._height_m = max(0.5, height_m)
        self._calibrated = calibrated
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

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pad = 14.0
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

        # Tables (render true projected floor footprint polygon when available, else fixed rectangle)
        tbl_w = max(36.0, min(64.0, fw * 0.16))
        tbl_h = max(24.0, min(42.0, fh * 0.15))
        for tbl in self._tables:
            fill = QColor("#2BB89A") if tbl.occupants_count > 0 else QColor("#E2E8F0")
            painter.setPen(QPen(QColor("#0F766E") if tbl.occupants_count > 0 else QColor("#94A3B8"), 1.6))
            painter.setBrush(fill)

            if tbl.norm_polygon and len(tbl.norm_polygon) >= 3:
                poly_pts = [
                    QPointF(floor_rect.left() + nx * fw, floor_rect.top() + ny * fh)
                    for nx, ny in tbl.norm_polygon
                ]
                poly = QPolygonF(poly_pts)
                painter.drawPolygon(poly)
                cx = sum(p.x() for p in poly_pts) / len(poly_pts)
                cy = sum(p.y() for p in poly_pts) / len(poly_pts)
                label_rect = QRectF(cx - 32.0, cy - 11.0, 64.0, 22.0)
            else:
                cx = floor_rect.left() + tbl.norm_x * fw
                cy = floor_rect.top() + tbl.norm_y * fh
                label_rect = QRectF(cx - tbl_w / 2.0, cy - tbl_h / 2.0, tbl_w, tbl_h)
                painter.drawRoundedRect(label_rect, 6.0, 6.0)

            painter.setPen(QColor("#FFFFFF") if tbl.occupants_count > 0 else QColor("#334155"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, f"T{tbl.table_id:02d} ({tbl.occupants_count})")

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
