"""Reusable card, KPI, pill, and alert widgets shared across CrewVision pages."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QPainter
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.theme import Colors, paint_vector_icon


class IconBadge(QWidget):
    """Rounded square badge displaying a crisp vector icon."""

    def __init__(
        self,
        icon_name: str,
        fg_color: str,
        bg_color: str,
        size: int = 42,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._fg_color = QColor(fg_color)
        self._bg_color = QColor(bg_color)
        self.setFixedSize(size, size)

    def set_icon(self, icon_name: str, fg_color: str, bg_color: str) -> None:
        self._icon_name = icon_name
        self._fg_color = QColor(fg_color)
        self._bg_color = QColor(bg_color)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._bg_color)
        painter.drawRoundedRect(QRectF(0.0, 0.0, self.width(), self.height()), 10.0, 10.0)
        pad = self.width() * 0.24
        icon_rect = QRectF(pad, pad, self.width() - 2 * pad, self.height() - 2 * pad)
        paint_vector_icon(painter, self._icon_name, icon_rect, self._fg_color, stroke_width=1.9)
        painter.end()


class CardFrame(QFrame):
    """Standard rounded white surface card with subtle border."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CardFrame")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)


class KpiCard(CardFrame):
    """Summary KPI card supporting icon badge, big metric, and optional delta pill."""

    def __init__(
        self,
        title: str,
        value: str,
        icon_name: str,
        icon_fg: str = Colors.TEAL,
        icon_bg: str = Colors.TEAL_LIGHT,
        delta_text: str | None = None,
        delta_tone: str = "positive",
        delta_suffix: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(82)

        root = QHBoxLayout(self)
        root.setContentsMargins(15, 11, 15, 11)
        root.setSpacing(12)

        self._badge = IconBadge(icon_name, icon_fg, icon_bg, size=42)
        root.addWidget(self._badge, alignment=Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(3)

        self._title_label = QLabel(title)
        self._title_label.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 12px; font-weight: 500; border: none; background: transparent;"
        )
        text_col.addWidget(self._title_label)

        self._value_label = QLabel(value)
        self._value_label.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 24px; font-weight: 700; border: none; background: transparent;"
        )
        text_col.addWidget(self._value_label)

        self._delta_row = QWidget()
        self._delta_row.setStyleSheet("background: transparent; border: none;")
        delta_layout = QHBoxLayout(self._delta_row)
        delta_layout.setContentsMargins(0, 2, 0, 0)
        delta_layout.setSpacing(6)

        self._delta_pill = QLabel()
        self._delta_suffix = QLabel()
        self._delta_suffix.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; border: none; background: transparent;"
        )
        delta_layout.addWidget(self._delta_pill)
        delta_layout.addWidget(self._delta_suffix)
        delta_layout.addStretch(1)

        text_col.addWidget(self._delta_row)
        root.addLayout(text_col, stretch=1)

        self.set_delta(delta_text, delta_tone, delta_suffix)

    def set_value(self, value: str) -> None:
        """Update the displayed KPI metric value."""
        self._value_label.setText(value)

    def set_delta(
        self,
        delta_text: str | None,
        tone: str = "positive",
        suffix: str | None = None,
    ) -> None:
        """Update or hide the trend delta badge and accompanying caption."""
        if not delta_text:
            self._delta_row.hide()
            return

        if tone == "warning":
            bg, fg = Colors.AMBER_LIGHT, Colors.AMBER_TEXT
        elif tone == "danger":
            bg, fg = Colors.RED_LIGHT, Colors.RED_TEXT
        else:
            bg, fg = Colors.TEAL_LIGHT, Colors.TEAL_TEXT

        self._delta_pill.setText(delta_text)
        self._delta_pill.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 6px; "
            "padding: 2px 7px; font-size: 11px; font-weight: 600; border: none;"
        )
        self._delta_suffix.setText(suffix or "")
        self._delta_suffix.setVisible(bool(suffix))
        self._delta_row.show()


class StatusPill(QPushButton):
    """Compact pill indicator (e.g. Live / Paused status)."""

    def __init__(self, text: str = "● Live", active: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFlat(True)
        self.set_state(text, active)

    def set_state(self, text: str, active: bool) -> None:
        self.setText(text)
        if active:
            bg, fg, border = "#DCFCE7", "#15803D", "#BBF7D0"
        else:
            bg, fg, border = Colors.AMBER_LIGHT, Colors.AMBER_TEXT, Colors.AMBER_BORDER
        self.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {bg};
                color: {fg};
                border: 1px solid {border};
                border-radius: 14px;
                padding: 5px 13px;
                font-size: 12px;
                font-weight: 600;
            }}
            """
        )


class AlertRowButton(QFrame):
    """Clickable Needs Attention item row with severity tint and chevron."""

    clicked = pyqtSignal()

    def __init__(
        self,
        severity: str,
        title: str,
        description: str,
        icon_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        if severity == "critical":
            bg, border, icon_fg = Colors.RED_SOFT, Colors.RED_BORDER, Colors.RED
        else:
            bg, border, icon_fg = Colors.AMBER_SOFT, Colors.AMBER_BORDER, Colors.AMBER

        self.setStyleSheet(
            f"AlertRowButton {{ background-color: {bg}; border: 1px solid {border}; border-radius: 9px; }}"
            f"AlertRowButton:hover {{ border-color: {icon_fg}; }}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(10)

        icon_widget = IconBadge(icon_name, icon_fg, bg, size=24)
        layout.addWidget(icon_widget)

        msg_label = QLabel(f"<b>{title}</b> — {description}")
        msg_label.setWordWrap(True)
        msg_label.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 12px; border: none; background: transparent;"
        )
        layout.addWidget(msg_label, stretch=1)

        chevron = QLabel("›")
        chevron.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 16px; font-weight: 600; border: none; background: transparent;"
        )
        layout.addWidget(chevron)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class CleanComboBox(QComboBox):
    """QComboBox painting a crisp vector down-chevron regardless of QPA theme."""

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = self.width() - 14.0
        cy = self.height() / 2.0 - 1.5
        from PyQt6.QtCore import QPointF
        from PyQt6.QtGui import QPen

        painter.setPen(
            QPen(QColor(Colors.TEXT_MUTED), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        painter.drawLine(QPointF(cx - 4.0, cy), QPointF(cx, cy + 4.0))
        painter.drawLine(QPointF(cx, cy + 4.0), QPointF(cx + 4.0, cy))
        painter.end()
