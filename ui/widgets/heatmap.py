"""Gaussian 2D floor movement heatmap widget for the Analytics page."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ui.data_models import HeatmapPoint
from ui.theme import Colors


def _build_heatmap_image(points: list[HeatmapPoint], width: int = 240, height: int = 120) -> QImage:
    """Compute an RGBA QImage visualizing relative movement density via 2D Gaussians."""
    if not points:
        img = QImage(width, height, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.transparent)
        return img

    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

    density = np.full((height, width), 0.14, dtype=np.float32)
    sigma_x = 0.095
    sigma_y = 0.165
    for pt in points:
        dx2 = ((xs - pt.norm_x) / sigma_x) ** 2
        dy2 = ((ys - pt.norm_y) / sigma_y) ** 2
        density += pt.intensity * np.exp(-0.5 * (dx2 + dy2))

    # Normalize to [0, 1]
    d_min = float(density.min())
    d_max = float(density.max())
    norm = (density - d_min) / max(1e-5, d_max - d_min)
    norm = np.clip(norm, 0.0, 1.0)

    # Piecewise color stops: sky-blue -> cyan -> soft yellow -> orange -> red
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r_stops = np.array([147, 103, 250, 249, 239], dtype=np.float32)
    g_stops = np.array([197, 232, 204, 115, 68], dtype=np.float32)
    b_stops = np.array([253, 249, 21, 22, 68], dtype=np.float32)
    a_stops = np.array([55, 110, 165, 200, 220], dtype=np.float32)

    flat = norm.ravel()
    rgba = np.empty((height * width, 4), dtype=np.uint8)
    rgba[:, 0] = np.interp(flat, stops, r_stops).astype(np.uint8)
    rgba[:, 1] = np.interp(flat, stops, g_stops).astype(np.uint8)
    rgba[:, 2] = np.interp(flat, stops, b_stops).astype(np.uint8)
    rgba[:, 3] = np.interp(flat, stops, a_stops).astype(np.uint8)

    buffer = rgba.reshape((height, width, 4)).tobytes()
    img = QImage(buffer, width, height, width * 4, QImage.Format.Format_RGBA8888)
    return img.copy()


class MovementHeatmapWidget(QWidget):
    """Floor schematic overlaid with Gaussian movement density and Low–High colorbar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[HeatmapPoint] = []
        self._cached_image: QImage | None = None
        self.setMinimumWidth(0)
        self.setMinimumHeight(165)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_points(self, points: list[HeatmapPoint]) -> None:
        """Update heatmap points and regenerate density field."""
        self._points = list(points)
        self._cached_image = _build_heatmap_image(self._points)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        colorbar_zone = 58.0
        floor = QRectF(
            26.0,
            6.0,
            max(120.0, self.width() - colorbar_zone - 34.0),
            max(100.0, self.height() - 12.0),
        )

        counter_w = max(56.0, floor.width() * 0.145)
        dining = QRectF(floor.left(), floor.top(), floor.width() - counter_w, floor.height())
        counter = QRectF(dining.right(), floor.top(), counter_w, floor.height())

        # Floor background + heatmap overlay inside dining area
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#F8FAFC"))
        painter.drawRect(floor)

        if self._cached_image is None:
            self._cached_image = _build_heatmap_image(self._points)
        painter.drawImage(dining, self._cached_image)

        # Architectural walls
        wall_pen = QPen(QColor("#94A3B8"), 2.0)
        painter.setPen(wall_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(floor)
        painter.drawRect(counter)

        # Entrance cutout on left wall
        ent_h = min(42.0, dining.height() * 0.30)
        ent_rect = QRectF(floor.left() - 22.0, floor.center().y() - ent_h / 2.0, 24.0, ent_h)
        painter.setPen(QPen(QColor("#94A3B8"), 1.6))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawRect(ent_rect)

        painter.setPen(QColor(Colors.TEXT_PRIMARY))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(floor.left() + 8.0, floor.center().y() - 12.0, 82.0, 24.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Entrance →",
        )

        # 8 schematic tables (2 rows x 4 columns)
        table_w = min(46.0, dining.width() * 0.13)
        table_h = min(28.0, dining.height() * 0.17)
        x_fracs = (0.25, 0.42, 0.59, 0.76)
        y_fracs = (0.24, 0.76)
        for yf in y_fracs:
            for xf in x_fracs:
                cx = dining.left() + dining.width() * xf
                cy = dining.top() + dining.height() * yf
                trect = QRectF(cx - table_w / 2.0, cy - table_h / 2.0, table_w, table_h)
                # Chairs
                painter.setPen(QPen(QColor("#64748B"), 1.0))
                painter.setBrush(QColor("#E2E8F0"))
                for dx in (-table_w * 0.22, table_w * 0.22):
                    painter.drawRoundedRect(QRectF(cx + dx - 5.0, trect.top() - 6.0, 10.0, 5.0), 2.0, 2.0)
                    painter.drawRoundedRect(QRectF(cx + dx - 5.0, trect.bottom() + 1.0, 10.0, 5.0), 2.0, 2.0)
                # Table
                painter.setBrush(QColor("#F8FAFC"))
                painter.drawRoundedRect(trect, 5.0, 5.0)

        # Service Counter box + text
        painter.setPen(QPen(QColor("#94A3B8"), 1.2))
        painter.setBrush(QColor("#F1F5F9"))
        painter.drawRect(counter.adjusted(8.0, 14.0, -8.0, -counter.height() * 0.72))
        painter.drawRect(counter.adjusted(8.0, counter.height() * 0.72, -8.0, -14.0))
        painter.setPen(QColor(Colors.TEXT_PRIMARY))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.drawText(counter, Qt.AlignmentFlag.AlignCenter, "Service\nCounter")

        # Vertical colorbar legend (High -> Low)
        cb_x = floor.right() + 14.0
        cb_top = floor.top() + 8.0
        cb_h = max(60.0, floor.height() - 16.0)
        cb_rect = QRectF(cb_x, cb_top, 12.0, cb_h)

        grad = QLinearGradient(0.0, cb_rect.top(), 0.0, cb_rect.bottom())
        grad.setColorAt(0.0, QColor(239, 68, 68))
        grad.setColorAt(0.28, QColor(249, 115, 22))
        grad.setColorAt(0.54, QColor(250, 204, 21))
        grad.setColorAt(0.78, QColor(103, 232, 249))
        grad.setColorAt(1.0, QColor(147, 197, 253))

        cb_path = QPainterPath()
        cb_path.addRoundedRect(cb_rect, 6.0, 6.0)
        painter.setPen(QPen(QColor(Colors.BORDER), 1.0))
        painter.setBrush(grad)
        painter.drawPath(cb_path)

        painter.setPen(QColor(Colors.TEXT_MUTED))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Medium))
        painter.drawText(
            QRectF(cb_x + 17.0, cb_rect.top() - 2.0, 38.0, 16.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "High",
        )
        painter.drawText(
            QRectF(cb_x + 17.0, cb_rect.bottom() - 14.0, 38.0, 16.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Low",
        )

        painter.end()
