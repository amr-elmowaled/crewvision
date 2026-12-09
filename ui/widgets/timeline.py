"""Horizontal zone-presence timeline widget for the Staff page."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ui.data_models import ZonePresenceSegment
from ui.theme import Colors

ZONE_COLORS: dict[str, str] = {
    "Main Hall": Colors.TEAL,
    "Service Counter": "#3B82F6",
    "Terrace": Colors.AMBER_FILL,
}


def _format_hour(hour_float: float) -> str:
    """Format fractional 24h float (e.g. 13.5) into 12-hour clock label."""
    total_mins = int(round(hour_float * 60))
    hrs = (total_mins // 60) % 24
    mins = total_mins % 60
    suffix = "AM" if hrs < 12 else "PM"
    disp_hr = hrs % 12 or 12
    return f"{disp_hr}:{mins:02d} {suffix}"


class ActivityTimelineWidget(QWidget):
    """Custom QPainter Gantt-style timeline showing observed presence per zone."""

    def __init__(
        self,
        start_hour: float = 10.0,
        end_hour: float = 16.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._start_hour = start_hour
        self._end_hour = end_hour
        self._zones: list[str] = ["Main Hall", "Service Counter", "Terrace"]
        self._segments: list[ZonePresenceSegment] = []
        self._bar_rects: list[tuple[ZonePresenceSegment, QRectF]] = []
        self._hover_idx: int | None = None

        self.setMouseTracking(True)
        self.setMinimumWidth(0)
        self.setMinimumHeight(145)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_timeline(
        self,
        zones: list[str],
        segments: list[ZonePresenceSegment],
    ) -> None:
        """Update displayed zone rows and presence intervals."""
        self._zones = list(zones) if zones else ["Main Hall", "Service Counter", "Terrace"]
        self._segments = list(segments)
        self._hover_idx = None
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_idx = None
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        hovered = None
        for idx, (seg, rect) in enumerate(self._bar_rects):
            if rect.adjusted(-2, -4, 2, 4).contains(pos):
                hovered = idx
                dur_mins = max(1, int(round((seg.end_hour - seg.start_hour) * 60)))
                hrs, mins = divmod(dur_mins, 60)
                dur_str = f"{hrs}h {mins}m" if hrs else f"{mins}m"
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"{seg.zone}: {_format_hour(seg.start_hour)} – {_format_hour(seg.end_hour)} ({dur_str})",
                    self,
                )
                break
        if hovered is None:
            QToolTip.hideText()
        if hovered != self._hover_idx:
            self._hover_idx = hovered
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        left_pad, right_pad, top_pad, bottom_pad = 112.0, 22.0, 26.0, 12.0
        plot = QRectF(
            left_pad,
            top_pad,
            max(80.0, self.width() - left_pad - right_pad),
            max(60.0, self.height() - top_pad - bottom_pad),
        )

        span = max(1.0, self._end_hour - self._start_hour)
        hour_count = int(round(span))

        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Medium))
        for i in range(hour_count + 1):
            hr = self._start_hour + i
            x = plot.left() + (i / hour_count) * plot.width()
            painter.setPen(QPen(QColor("#E2E8F0"), 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

            disp_hr = int(hr) % 12 or 12
            suffix = "AM" if hr < 12 else "PM"
            painter.setPen(QColor(Colors.TEXT_MUTED))
            painter.drawText(
                QRectF(x - 24.0, 2.0, 48.0, 20.0),
                Qt.AlignmentFlag.AlignCenter,
                f"{disp_hr} {suffix}",
            )

        n_zones = len(self._zones)
        row_h = plot.height() / max(1, n_zones)
        bar_h = min(14.0, row_h * 0.42)

        zone_y: dict[str, float] = {}
        for idx, zone_name in enumerate(self._zones):
            cy = plot.top() + (idx + 0.5) * row_h
            zone_y[zone_name] = cy

            painter.setPen(QColor(Colors.TEXT_PRIMARY))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Medium))
            painter.drawText(
                QRectF(4.0, cy - 11.0, left_pad - 14.0, 22.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                zone_name,
            )

            painter.setPen(QPen(QColor("#F1F5F9"), 1.0))
            painter.drawLine(QPointF(plot.left(), cy), QPointF(plot.right(), cy))

        rects: list[tuple[ZonePresenceSegment, QRectF]] = []
        for idx, seg in enumerate(self._segments):
            if seg.zone not in zone_y:
                continue
            cy = zone_y[seg.zone]
            s_frac = max(0.0, min(1.0, (seg.start_hour - self._start_hour) / span))
            e_frac = max(0.0, min(1.0, (seg.end_hour - self._start_hour) / span))
            if e_frac <= s_frac:
                continue
            x1 = plot.left() + s_frac * plot.width()
            x2 = plot.left() + e_frac * plot.width()
            rect = QRectF(x1, cy - bar_h / 2.0, max(6.0, x2 - x1), bar_h)
            rects.append((seg, rect))

            base_color = QColor(ZONE_COLORS.get(seg.zone, Colors.TEAL))
            if idx == self._hover_idx:
                base_color = base_color.darker(112)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(base_color)
            painter.drawRoundedRect(rect, bar_h / 2.0, bar_h / 2.0)

        self._bar_rects = rects
        painter.end()
