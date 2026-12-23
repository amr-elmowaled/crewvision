"""Custom HiDPI vector chart widgets built with QPainter for Overview and Analytics."""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from ui.data_models import TimeSeriesPoint
from ui.theme import Colors


_UNSET = object()


def _nice_axis_ticks(raw_max: float, min_ticks: int = 4, max_ticks: int = 6) -> tuple[float, int]:
    """Return ``(axis_max, tick_count)`` with crisp round tick intervals."""
    if raw_max <= 0:
        return 10.0, 5
    padded = raw_max * 1.06
    exp = math.floor(math.log10(padded))
    candidates: list[float] = []
    for power in (exp - 2, exp - 1, exp):
        base = 10.0**power
        for mult in (1.0, 2.0, 2.5, 5.0):
            candidates.append(mult * base)

    for step in sorted(candidates):
        ticks = int(math.ceil(padded / step))
        if min_ticks <= ticks <= max_ticks:
            return step * ticks, ticks

    step = candidates[-1]
    ticks = max(min_ticks, int(math.ceil(padded / step)))
    return step * ticks, ticks


def _nice_axis_max(raw_max: float) -> float:
    """Compute a clean rounded upper bound for chart Y/X scales."""
    axis_max, _ = _nice_axis_ticks(raw_max)
    return axis_max


class SmoothAreaChartWidget(QWidget):
    """Smooth Catmull-Rom spline line & gradient-area chart with hover tooltips."""

    def __init__(
        self,
        y_axis_title: str = "",
        y_max_override: float | None = None,
        y_tick_count: int = 5,
        label_stride: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._points: list[TimeSeriesPoint] = []
        self._y_axis_title = y_axis_title
        self._y_max_override = y_max_override
        self._y_tick_count = max(2, y_tick_count)
        self._label_stride = max(1, label_stride)
        self._hover_index: int | None = None
        self._node_positions: list[QPointF] = []

        self.setMouseTracking(True)
        self.setMinimumWidth(0)
        self.setMinimumHeight(155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(
        self,
        points: list[TimeSeriesPoint],
        y_max_override: float | None | object = _UNSET,
    ) -> None:
        """Replace chart series points and trigger repaint.

        Passing ``y_max_override=None`` clears any previous cap and enables
        automatic Y-axis scaling; omitting it preserves the existing cap.
        """
        self._points = list(points)
        if y_max_override is not _UNSET:
            self._y_max_override = y_max_override  # type: ignore[assignment]
        self._hover_index = None
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_index = None
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self._node_positions:
            return
        pos = event.position()
        best_idx = min(
            range(len(self._node_positions)),
            key=lambda i: abs(self._node_positions[i].x() - pos.x()),
        )
        if abs(self._node_positions[best_idx].x() - pos.x()) <= 36:
            if self._hover_index != best_idx:
                self._hover_index = best_idx
                self.update()
        elif self._hover_index is not None:
            self._hover_index = None
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        left_pad = 58.0 if self._y_axis_title else 46.0
        right_pad = 20.0
        top_pad = 16.0
        bottom_pad = 30.0
        plot = QRectF(
            left_pad,
            top_pad,
            max(40.0, self.width() - left_pad - right_pad),
            max(40.0, self.height() - top_pad - bottom_pad),
        )

        # Determine Y scale
        max_val = max((p.value for p in self._points), default=10.0)
        if self._y_max_override is not None:
            y_max = self._y_max_override
            tick_count = self._y_tick_count
        else:
            y_max, tick_count = _nice_axis_ticks(max_val, min_ticks=4, max_ticks=6)

        # Horizontal gridlines + Y labels
        tick_font = QFont("Segoe UI", 9)
        painter.setFont(tick_font)
        grid_pen = QPen(QColor("#E2E8F0"), 1.0)
        for i in range(tick_count + 1):
            frac = i / tick_count
            y_pos = plot.bottom() - frac * plot.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot.left(), y_pos), QPointF(plot.right(), y_pos))

            val = int(round(frac * y_max))
            painter.setPen(QColor(Colors.TEXT_MUTED))
            painter.drawText(
                QRectF(4.0, y_pos - 9.0, left_pad - 12.0, 18.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                str(val),
            )

        # Optional rotated Y-axis title
        if self._y_axis_title:
            painter.save()
            painter.translate(14.0, plot.center().y())
            painter.rotate(-90)
            painter.setPen(QColor(Colors.TEXT_MUTED))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Medium))
            painter.drawText(
                QRectF(-60.0, -10.0, 120.0, 20.0),
                Qt.AlignmentFlag.AlignCenter,
                self._y_axis_title,
            )
            painter.restore()

        n = len(self._points)
        if n == 0:
            self._node_positions = []
            painter.end()
            return

        # Compute node coordinates
        nodes: list[QPointF] = []
        for idx, pt in enumerate(self._points):
            x_frac = 0.5 if n == 1 else idx / (n - 1)
            x = plot.left() + x_frac * plot.width()
            y_frac = max(0.0, min(1.0, pt.value / y_max))
            y = plot.bottom() - y_frac * plot.height()
            nodes.append(QPointF(x, y))
        self._node_positions = nodes

        # Build Catmull-Rom smooth spline path
        line_path = QPainterPath(nodes[0])
        if n == 2:
            line_path.lineTo(nodes[1])
        elif n > 2:
            tension = 0.22
            for i in range(n - 1):
                p0 = nodes[max(0, i - 1)]
                p1 = nodes[i]
                p2 = nodes[i + 1]
                p3 = nodes[min(n - 1, i + 2)]
                cp1 = QPointF(
                    p1.x() + (p2.x() - p0.x()) * tension,
                    p1.y() + (p2.y() - p0.y()) * tension,
                )
                cp2 = QPointF(
                    p2.x() - (p3.x() - p1.x()) * tension,
                    p2.y() - (p3.y() - p1.y()) * tension,
                )
                # Clamp control point y to plot bounds to prevent overshoot below zero line
                cp1.setY(max(plot.top(), min(plot.bottom(), cp1.y())))
                cp2.setY(max(plot.top(), min(plot.bottom(), cp2.y())))
                line_path.cubicTo(cp1, cp2, p2)

        # Gradient fill under curve
        area_path = QPainterPath(line_path)
        area_path.lineTo(nodes[-1].x(), plot.bottom())
        area_path.lineTo(nodes[0].x(), plot.bottom())
        area_path.closeSubpath()

        grad = QLinearGradient(0.0, plot.top(), 0.0, plot.bottom())
        grad.setColorAt(0.0, QColor(15, 157, 138, 68))
        grad.setColorAt(1.0, QColor(15, 157, 138, 6))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawPath(area_path)

        # Stroke spline curve
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(Colors.TEAL), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(line_path)

        # X-axis labels (collision-free adaptive spacing) & data point circles
        painter.setFont(tick_font)
        fm = QFontMetrics(tick_font)
        max_lbl_w = max((fm.horizontalAdvance(pt.label) for pt in self._points), default=42)
        min_gap_px = max(62.0, float(max_lbl_w) + 16.0)
        max_labels = max(2, int(plot.width() // min_gap_px))
        eff_stride = max(self._label_stride, int(math.ceil(n / max_labels)))

        last_label_x = -1e9
        label_w = max(56.0, float(max_lbl_w) + 8.0)
        for idx, (pt, pos) in enumerate(zip(self._points, nodes)):
            want_label = (idx % eff_stride == 0) or (idx == n - 1)
            if want_label and (pos.x() - last_label_x) >= min_gap_px:
                # If near the end, avoid overlapping with the final label
                if idx != n - 1 and (nodes[-1].x() - pos.x()) < min_gap_px * 0.85:
                    want_label = False
                if want_label:
                    lx = max(plot.left() - 6.0, min(plot.right() + 6.0 - label_w, pos.x() - label_w / 2.0))
                    painter.setPen(QColor(Colors.TEXT_MUTED))
                    painter.drawText(
                        QRectF(lx, plot.bottom() + 6.0, label_w, 18.0),
                        Qt.AlignmentFlag.AlignCenter,
                        pt.label,
                    )
                    last_label_x = pos.x()

            is_hovered = idx == self._hover_index
            radius = 5.0 if is_hovered else 3.5
            painter.setPen(QPen(QColor(Colors.TEAL), 2.0))
            painter.setBrush(QColor(Colors.BG_SURFACE))
            painter.drawEllipse(pos, radius, radius)

        # Hover vertical guide and floating value badge
        if self._hover_index is not None and 0 <= self._hover_index < n:
            hp = nodes[self._hover_index]
            hpt = self._points[self._hover_index]
            painter.setPen(QPen(QColor(Colors.TEAL_BORDER), 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(hp.x(), plot.top()), QPointF(hp.x(), plot.bottom()))

            tip = f"{hpt.label}: {int(round(hpt.value))}"
            fm = QFontMetrics(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            tw = fm.horizontalAdvance(tip) + 18
            th = 24.0
            tx = max(plot.left(), min(plot.right() - tw, hp.x() - tw / 2.0))
            ty = max(4.0, hp.y() - th - 10.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(Colors.TEXT_PRIMARY))
            painter.drawRoundedRect(QRectF(tx, ty, tw, th), 6.0, 6.0)
            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            painter.drawText(QRectF(tx, ty, tw, th), Qt.AlignmentFlag.AlignCenter, tip)

        painter.end()


class VerticalBarChartWidget(QWidget):
    """Vertical rounded bar chart with percentage labels above each bar."""

    def __init__(
        self,
        unit_suffix: str = "%",
        max_value: float = 100.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._points: list[TimeSeriesPoint] = []
        self._unit_suffix = unit_suffix
        self._max_value = max_value
        self._bar_rects: list[QRectF] = []
        self._hover_index: int | None = None

        self.setMouseTracking(True)
        self.setMinimumWidth(0)
        self.setMinimumHeight(155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(self, points: list[TimeSeriesPoint], max_value: float | None = None) -> None:
        self._points = list(points)
        if max_value is not None:
            self._max_value = max_value
        self._hover_index = None
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_index = None
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hovered = None
        for idx, rect in enumerate(self._bar_rects):
            if rect.adjusted(-6, -24, 6, 8).contains(pos):
                hovered = idx
                break
        if hovered != self._hover_index:
            self._hover_index = hovered
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        left_pad, right_pad, top_pad, bottom_pad = 44.0, 14.0, 24.0, 28.0
        plot = QRectF(
            left_pad,
            top_pad,
            max(40.0, self.width() - left_pad - right_pad),
            max(40.0, self.height() - top_pad - bottom_pad),
        )

        # Gridlines 0..100%
        painter.setFont(QFont("Segoe UI", 9))
        for i in range(6):
            frac = i / 5
            y_pos = plot.bottom() - frac * plot.height()
            painter.setPen(QPen(QColor("#E2E8F0"), 1.0))
            painter.drawLine(QPointF(plot.left(), y_pos), QPointF(plot.right(), y_pos))
            painter.setPen(QColor(Colors.TEXT_MUTED))
            lbl = f"{int(round(frac * self._max_value))}{self._unit_suffix}"
            painter.drawText(
                QRectF(2.0, y_pos - 9.0, left_pad - 8.0, 18.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                lbl,
            )

        n = len(self._points)
        if n == 0:
            self._bar_rects = []
            painter.end()
            return

        slot_w = plot.width() / n
        bar_w = min(44.0, slot_w * 0.62)
        rects: list[QRectF] = []

        for idx, pt in enumerate(self._points):
            cx = plot.left() + (idx + 0.5) * slot_w
            frac = max(0.0, min(1.0, pt.value / max(1.0, self._max_value)))
            bh = frac * plot.height()
            bx = cx - bar_w / 2.0
            by = plot.bottom() - bh
            bar_rect = QRectF(bx, by, bar_w, bh)
            rects.append(bar_rect)

            is_hovered = idx == self._hover_index
            color = QColor(Colors.TEAL_HOVER if is_hovered else Colors.TEAL)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            # Rounded top bar path
            path = QPainterPath()
            r = min(6.0, bh / 2.0)
            path.moveTo(bar_rect.left(), bar_rect.bottom())
            path.lineTo(bar_rect.left(), bar_rect.top() + r)
            path.quadTo(bar_rect.left(), bar_rect.top(), bar_rect.left() + r, bar_rect.top())
            path.lineTo(bar_rect.right() - r, bar_rect.top())
            path.quadTo(bar_rect.right(), bar_rect.top(), bar_rect.right(), bar_rect.top() + r)
            path.lineTo(bar_rect.right(), bar_rect.bottom())
            path.closeSubpath()
            painter.drawPath(path)

            # Value label above bar
            painter.setPen(QColor(Colors.TEAL_TEXT if is_hovered else Colors.TEXT_PRIMARY))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold if is_hovered else QFont.Weight.DemiBold))
            painter.drawText(
                QRectF(cx - 26.0, by - 20.0, 52.0, 18.0),
                Qt.AlignmentFlag.AlignCenter,
                f"{int(round(pt.value))}{self._unit_suffix}",
            )

            # X category label
            painter.setPen(QColor(Colors.TEXT_PRIMARY if is_hovered else Colors.TEXT_MUTED))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold if is_hovered else QFont.Weight.Normal))
            painter.drawText(
                QRectF(cx - slot_w / 2.0, plot.bottom() + 5.0, slot_w, 18.0),
                Qt.AlignmentFlag.AlignCenter,
                pt.label,
            )

        self._bar_rects = rects
        painter.end()


class HorizontalBarChartWidget(QWidget):
    """Horizontal rounded bar chart for staff service-visit comparisons."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._points: list[TimeSeriesPoint] = []
        self._bar_rects: list[QRectF] = []
        self._hover_index: int | None = None

        self.setMouseTracking(True)
        self.setMinimumWidth(0)
        self.setMinimumHeight(165)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(self, points: list[TimeSeriesPoint]) -> None:
        self._points = list(points)
        self._hover_index = None
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_index = None
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hovered = None
        for idx, rect in enumerate(self._bar_rects):
            if rect.adjusted(-60, -4, 40, 4).contains(pos):
                hovered = idx
                break
        if hovered != self._hover_index:
            self._hover_index = hovered
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        left_pad, right_pad, top_pad, bottom_pad = 64.0, 50.0, 10.0, 26.0
        plot = QRectF(
            left_pad,
            top_pad,
            max(40.0, self.width() - left_pad - right_pad),
            max(40.0, self.height() - top_pad - bottom_pad),
        )

        raw_max = max((p.value for p in self._points), default=100.0)
        x_max, tick_count = _nice_axis_ticks(raw_max, min_ticks=4, max_ticks=6)

        # Vertical subtle scale ticks
        painter.setFont(QFont("Segoe UI", 9))
        for i in range(tick_count + 1):
            frac = i / tick_count
            x_pos = plot.left() + frac * plot.width()
            painter.setPen(QPen(QColor("#E2E8F0"), 1.0))
            painter.drawLine(QPointF(x_pos, plot.top()), QPointF(x_pos, plot.bottom()))
            painter.setPen(QColor(Colors.TEXT_MUTED))
            painter.drawText(
                QRectF(x_pos - 26.0, plot.bottom() + 4.0, 52.0, 18.0),
                Qt.AlignmentFlag.AlignCenter,
                str(int(round(frac * x_max))),
            )

        n = len(self._points)
        if n == 0:
            self._bar_rects = []
            painter.end()
            return

        row_h = plot.height() / n
        bar_h = min(24.0, row_h * 0.56)
        rects: list[QRectF] = []

        for idx, pt in enumerate(self._points):
            cy = plot.top() + (idx + 0.5) * row_h
            frac = max(0.0, min(1.0, pt.value / max(1.0, x_max)))
            bw = frac * plot.width()
            bar_rect = QRectF(plot.left(), cy - bar_h / 2.0, bw, bar_h)
            rects.append(bar_rect)

            is_hovered = idx == self._hover_index

            # Row label on left
            painter.setPen(QColor(Colors.TEAL_TEXT if is_hovered else Colors.TEXT_PRIMARY))
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold if is_hovered else QFont.Weight.Medium))
            painter.drawText(
                QRectF(4.0, cy - 11.0, left_pad - 12.0, 22.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                pt.label,
            )

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(Colors.TEAL_HOVER if is_hovered else Colors.TEAL))
            r = min(5.0, bw / 2.0, bar_h / 2.0)
            path = QPainterPath()
            path.moveTo(bar_rect.left(), bar_rect.top())
            path.lineTo(bar_rect.right() - r, bar_rect.top())
            path.quadTo(bar_rect.right(), bar_rect.top(), bar_rect.right(), bar_rect.top() + r)
            path.lineTo(bar_rect.right(), bar_rect.bottom() - r)
            path.quadTo(bar_rect.right(), bar_rect.bottom(), bar_rect.right() - r, bar_rect.bottom())
            path.lineTo(bar_rect.left(), bar_rect.bottom())
            path.closeSubpath()
            painter.drawPath(path)

            # Numeric label at bar tip
            val_int = int(round(pt.value))
            val_txt = f"{val_int:,}" if val_int >= 1000 else str(val_int)
            painter.setPen(QColor(Colors.TEAL_TEXT if is_hovered else Colors.TEXT_PRIMARY))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold if is_hovered else QFont.Weight.DemiBold))
            painter.drawText(
                QRectF(bar_rect.right() + 6.0, cy - 10.0, 44.0, 20.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                val_txt,
            )

        if self._hover_index is not None and 0 <= self._hover_index < n:
            hpt = self._points[self._hover_index]
            hrect = rects[self._hover_index]
            tip = f"{hpt.label}: {int(round(hpt.value)):,} service visits"
            tip_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
            fm = QFontMetrics(tip_font)
            tw = fm.horizontalAdvance(tip) + 18.0
            th = 24.0
            tx = max(plot.left(), min(self.width() - tw - 6.0, hrect.right() - tw * 0.5))
            ty = max(2.0, hrect.top() - th - 5.0)
            if ty < 4.0:
                ty = hrect.bottom() + 5.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(Colors.TEXT_PRIMARY))
            painter.drawRoundedRect(QRectF(tx, ty, tw, th), 6.0, 6.0)
            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(tip_font)
            painter.drawText(QRectF(tx, ty, tw, th), Qt.AlignmentFlag.AlignCenter, tip)

        self._bar_rects = rects
        painter.end()
