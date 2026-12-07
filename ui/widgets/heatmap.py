"""Gaussian 2D floor movement heatmap widget for the Analytics page."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ui.data_models import HeatmapPoint
from ui.theme import Colors


def _build_heatmap_field(
    points: list[HeatmapPoint],
    width: int = 260,
    height: int = 130,
) -> tuple[QImage, np.ndarray]:
    """Compute an RGBA QImage and normalized density grid via 2D Gaussians."""
    if not points:
        img = QImage(width, height, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        return img, np.zeros((height, width), dtype=np.float32)

    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

    density = np.full((height, width), 0.10, dtype=np.float32)
    sigma_x = 0.088
    sigma_y = 0.145
    for pt in points:
        dx2 = ((xs - pt.norm_x) / sigma_x) ** 2
        dy2 = ((ys - pt.norm_y) / sigma_y) ** 2
        density += pt.intensity * np.exp(-0.5 * (dx2 + dy2))

    # Normalize to [0, 1] with gentle gamma lift for crisp hotspot peaks
    d_min = float(density.min())
    d_max = float(density.max())
    norm = (density - d_min) / max(1e-5, d_max - d_min)
    norm = np.clip(norm, 0.0, 1.0)

    # Piecewise color stops: pale sky-blue -> cyan -> yellow -> orange -> red
    stops = np.array([0.0, 0.22, 0.48, 0.74, 1.0], dtype=np.float32)
    r_stops = np.array([186, 125, 253, 251, 239], dtype=np.float32)
    g_stops = np.array([220, 211, 224, 146, 68], dtype=np.float32)
    b_stops = np.array([253, 252, 71, 60, 68], dtype=np.float32)
    a_stops = np.array([65, 115, 175, 212, 232], dtype=np.float32)

    flat = norm.ravel()
    rgba = np.empty((height * width, 4), dtype=np.uint8)
    rgba[:, 0] = np.interp(flat, stops, r_stops).astype(np.uint8)
    rgba[:, 1] = np.interp(flat, stops, g_stops).astype(np.uint8)
    rgba[:, 2] = np.interp(flat, stops, b_stops).astype(np.uint8)
    rgba[:, 3] = np.interp(flat, stops, a_stops).astype(np.uint8)

    buffer = rgba.reshape((height, width, 4)).tobytes()
    img = QImage(buffer, width, height, width * 4, QImage.Format.Format_RGBA8888)
    return img.copy(), norm


def _classify_floor_zone(norm_x: float, norm_y: float) -> str:
    """Return a readable restaurant zone label for a normalized dining point."""
    if norm_x < 0.16:
        return "Entrance Corridor"
    if norm_x > 0.80:
        return "Service Counter Approach"
    if norm_y < 0.34:
        return "Upper Dining Row"
    if norm_y > 0.66:
        return "Lower Dining Row"
    return "Main Walkway"


def _draw_corner_plant(painter: QPainter, cx: float, cy: float, radius: float = 7.0) -> None:
    """Draw a minimal stylized botanical accent matching the Analytics floor plan."""
    painter.save()
    painter.setPen(QPen(QColor("#15803D"), 1.0))
    painter.setBrush(QColor("#86EFAC"))
    for dx, dy in ((-radius * 0.55, -radius * 0.45), (radius * 0.55, -radius * 0.45),
                   (-radius * 0.50, radius * 0.50), (radius * 0.50, radius * 0.50)):
        leaf = QPainterPath()
        leaf.moveTo(cx, cy)
        leaf.quadTo(cx + dx * 1.4, cy, cx + dx, cy + dy)
        leaf.quadTo(cx, cy + dy * 1.3, cx, cy)
        painter.drawPath(leaf)
    painter.setBrush(QColor("#22C55E"))
    painter.drawEllipse(QPointF(cx, cy), 1.8, 1.8)
    painter.restore()


class MovementHeatmapWidget(QWidget):
    """Floor schematic overlaid with Gaussian movement density and Low–High colorbar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[HeatmapPoint] = []
        self._cached_image: QImage | None = None
        self._density_grid: np.ndarray | None = None
        self._dining_rect: QRectF = QRectF()
        self.setMouseTracking(True)
        self.setMinimumWidth(0)
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_points(self, points: list[HeatmapPoint]) -> None:
        """Update heatmap points and regenerate density field."""
        self._points = list(points)
        self._cached_image, self._density_grid = _build_heatmap_field(self._points)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        QToolTip.hideText()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._density_grid is not None and self._dining_rect.width() > 0 and self._dining_rect.contains(pos):
            nx = (pos.x() - self._dining_rect.left()) / self._dining_rect.width()
            ny = (pos.y() - self._dining_rect.top()) / self._dining_rect.height()
            nx = max(0.0, min(0.999, nx))
            ny = max(0.0, min(0.999, ny))
            gh, gw = self._density_grid.shape
            val = float(self._density_grid[int(ny * gh), int(nx * gw)])
            pct = int(round(val * 100.0))
            tier = "High" if pct >= 70 else ("Moderate" if pct >= 35 else "Low")
            zone = _classify_floor_zone(nx, ny)
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{zone} · {tier} activity ({pct}% relative density)",
                self,
            )
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        colorbar_zone = 58.0
        left_alcove = 22.0
        floor = QRectF(
            left_alcove + 4.0,
            6.0,
            max(120.0, self.width() - colorbar_zone - left_alcove - 12.0),
            max(104.0, self.height() - 12.0),
        )

        counter_w = max(58.0, floor.width() * 0.145)
        dining = QRectF(floor.left(), floor.top(), floor.width() - counter_w, floor.height())
        counter = QRectF(dining.right(), floor.top(), counter_w, floor.height())
        self._dining_rect = dining

        # Base floor + heatmap density inside dining hall
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F8FAFC"))
        painter.drawRect(floor)

        if self._cached_image is None:
            self._cached_image, self._density_grid = _build_heatmap_field(self._points)
        painter.drawImage(dining, self._cached_image)

        # Architectural perimeter walls with an open left-side entrance alcove
        ent_h = min(44.0, dining.height() * 0.30)
        ent_top = floor.center().y() - ent_h / 2.0
        ent_bot = floor.center().y() + ent_h / 2.0

        # Alcove background bridging entrance into dining floor
        alcove_rect = QRectF(floor.left() - left_alcove, ent_top, left_alcove + 2.0, ent_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRect(alcove_rect)

        wall_pen = QPen(QColor("#64748B"), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap)
        painter.setPen(wall_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Top, right, bottom outer walls
        painter.drawLine(QPointF(floor.left(), floor.top()), QPointF(floor.right(), floor.top()))
        painter.drawLine(QPointF(floor.right(), floor.top()), QPointF(floor.right(), floor.bottom()))
        painter.drawLine(QPointF(floor.left(), floor.bottom()), QPointF(floor.right(), floor.bottom()))
        # Left wall segments above and below entrance opening
        painter.drawLine(QPointF(floor.left(), floor.top()), QPointF(floor.left(), ent_top))
        painter.drawLine(QPointF(floor.left(), ent_bot), QPointF(floor.left(), floor.bottom()))
        # Entrance alcove frame + subtle door-swing arc
        painter.drawLine(QPointF(floor.left() - left_alcove, ent_top), QPointF(floor.left(), ent_top))
        painter.drawLine(
            QPointF(floor.left() - left_alcove, ent_top),
            QPointF(floor.left() - left_alcove, ent_bot),
        )
        swing_r = min(14.0, left_alcove * 0.65)
        painter.setPen(QPen(QColor("#94A3B8"), 1.3))
        arc_path = QPainterPath()
        arc_path.moveTo(floor.left() - left_alcove, ent_bot)
        arc_path.arcTo(
            QRectF(floor.left() - left_alcove - swing_r, ent_bot - swing_r, swing_r * 2.0, swing_r * 2.0),
            270.0,
            90.0,
        )
        painter.drawPath(arc_path)

        # Service Counter partition wall
        painter.setPen(QPen(QColor("#64748B"), 1.6))
        painter.drawLine(QPointF(counter.left(), counter.top()), QPointF(counter.left(), counter.bottom()))

        # Entrance label
        painter.setPen(QColor(Colors.TEXT_PRIMARY))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(floor.left() - left_alcove + 6.0, ent_top, 92.0, ent_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Entrance →",
        )

        # 4 decorative corner plants matching mockup
        plant_inset_x = 14.0
        plant_inset_y = 14.0
        for px, py in (
            (dining.left() + plant_inset_x, dining.top() + plant_inset_y),
            (dining.right() - plant_inset_x, dining.top() + plant_inset_y),
            (dining.left() + plant_inset_x, dining.bottom() - plant_inset_y),
            (dining.right() - plant_inset_x, dining.bottom() - plant_inset_y),
        ):
            _draw_corner_plant(painter, px, py)

        # 8 schematic tables (2 rows x 4 columns) with 6 seats each
        table_w = min(44.0, dining.width() * 0.12)
        table_h = min(28.0, dining.height() * 0.17)
        x_fracs = (0.24, 0.41, 0.58, 0.75)
        y_fracs = (0.24, 0.76)
        chair_pen = QPen(QColor("#64748B"), 1.0)
        for yf in y_fracs:
            for xf in x_fracs:
                cx = dining.left() + dining.width() * xf
                cy = dining.top() + dining.height() * yf
                trect = QRectF(cx - table_w / 2.0, cy - table_h / 2.0, table_w, table_h)

                # Chairs (2 top, 2 bottom, 1 left, 1 right)
                painter.setPen(chair_pen)
                painter.setBrush(QColor("#E2E8F0"))
                for dx in (-table_w * 0.22, table_w * 0.22):
                    painter.drawRoundedRect(QRectF(cx + dx - 5.0, trect.top() - 6.0, 10.0, 5.0), 2.0, 2.0)
                    painter.drawRoundedRect(QRectF(cx + dx - 5.0, trect.bottom() + 1.0, 10.0, 5.0), 2.0, 2.0)
                painter.drawRoundedRect(QRectF(trect.left() - 6.0, cy - 5.0, 5.0, 10.0), 2.0, 2.0)
                painter.drawRoundedRect(QRectF(trect.right() + 1.0, cy - 5.0, 5.0, 10.0), 2.0, 2.0)

                # Tabletop
                painter.setPen(QPen(QColor("#64748B"), 1.2))
                painter.setBrush(QColor("#F8FAFC"))
                painter.drawRoundedRect(trect, 5.0, 5.0)

        # Service Counter fixture rectangles + label
        fixture_w = min(22.0, counter.width() * 0.36)
        fixture_h = min(24.0, counter.height() * 0.15)
        painter.setPen(QPen(QColor("#94A3B8"), 1.1))
        painter.setBrush(QColor("#F1F5F9"))
        painter.drawRect(QRectF(counter.right() - fixture_w - 6.0, counter.top() + 14.0, fixture_w, fixture_h))
        painter.drawRect(
            QRectF(counter.right() - fixture_w - 6.0, counter.bottom() - fixture_h - 14.0, fixture_w, fixture_h)
        )
        painter.setPen(QColor(Colors.TEXT_PRIMARY))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(counter, Qt.AlignmentFlag.AlignCenter, "Service\nCounter")

        # Vertical colorbar legend (High -> Low)
        cb_x = floor.right() + 14.0
        cb_top = floor.top() + 10.0
        cb_h = max(60.0, floor.height() - 20.0)
        cb_rect = QRectF(cb_x, cb_top, 11.0, cb_h)

        grad = QLinearGradient(0.0, cb_rect.top(), 0.0, cb_rect.bottom())
        grad.setColorAt(0.0, QColor(239, 68, 68))
        grad.setColorAt(0.28, QColor(251, 146, 60))
        grad.setColorAt(0.55, QColor(253, 224, 71))
        grad.setColorAt(0.78, QColor(125, 211, 252))
        grad.setColorAt(1.0, QColor(186, 220, 253))

        cb_path = QPainterPath()
        cb_path.addRoundedRect(cb_rect, 5.5, 5.5)
        painter.setPen(QPen(QColor(Colors.BORDER), 1.0))
        painter.setBrush(grad)
        painter.drawPath(cb_path)

        painter.setPen(QColor(Colors.TEXT_MUTED))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Medium))
        painter.drawText(
            QRectF(cb_x + 16.0, cb_rect.top() - 2.0, 38.0, 16.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "High",
        )
        painter.drawText(
            QRectF(cb_x + 16.0, cb_rect.bottom() - 14.0, 38.0, 16.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Low",
        )

        painter.end()
