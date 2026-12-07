"""Reusable card, KPI, pill, and alert widgets shared across CrewVision pages."""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QPainter
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.data_models import TableState, TableStatus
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
        self.setMinimumWidth(0)
        self.setMinimumHeight(76)

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(12)

        self._badge = IconBadge(icon_name, icon_fg, icon_bg, size=40)
        root.addWidget(self._badge, alignment=Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self._title_label = QLabel(title)
        self._title_label.setWordWrap(True)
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


class FlowLayout(QLayout):
    """Responsive wrapping layout for legend chips and tag groups."""

    def __init__(self, spacing: int = 10, v_spacing: int = 6, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_spacing = spacing
        self._v_spacing = v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), dry_run=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, dry_run=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        size += QSize(left + right, top + bottom)
        return size

    def _do_layout(self, rect: QRect, dry_run: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        effective = rect.adjusted(left, top, -right, -bottom)
        x = effective.x()
        y = effective.y()
        line_height = 0

        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_spacing
            if next_x - self._h_spacing > effective.right() and line_height > 0:
                x = effective.x()
                y += line_height + self._v_spacing
                next_x = x + hint.width() + self._h_spacing
                line_height = 0
            if not dry_run:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())

        return y + line_height - rect.y() + bottom


class PillToggleButton(QPushButton):
    """Checkable pill button used for filter chips and segmented view toggles."""

    def __init__(
        self,
        text: str,
        variant: str = "chip",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._variant = variant
        self.setCheckable(True)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFlat(True)
        self.toggled.connect(self._refresh_style)
        self._refresh_style(self.isChecked())

    def _refresh_style(self, checked: bool) -> None:
        if self._variant == "segment":
            if checked:
                bg, fg, border = Colors.TEXT_PRIMARY, "#FFFFFF", Colors.TEXT_PRIMARY
            else:
                bg, fg, border = Colors.BG_SURFACE, Colors.TEXT_SECONDARY, Colors.BORDER
            radius = 8
            padding = "6px 12px"
        else:
            if checked:
                bg, fg, border = Colors.TEAL_LIGHT, Colors.TEAL_TEXT, Colors.TEAL_BORDER
            else:
                bg, fg, border = Colors.BG_SURFACE, Colors.TEXT_SECONDARY, Colors.BORDER
            radius = 16
            padding = "6px 14px"

        self.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {bg};
                color: {fg};
                border: 1px solid {border};
                border-radius: {radius}px;
                padding: {padding};
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                border-color: {Colors.BORDER_STRONG if not checked else border};
            }}
            """
        )


class TableTileButton(CardFrame):
    """Clickable grid tile summarizing a single table's live status."""

    clicked = pyqtSignal(int)

    def __init__(self, table: TableState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._table_id = table.table_id
        self._selected = False
        self.setMinimumHeight(92)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.addWidget(IconBadge("tables", Colors.TEXT_SECONDARY, Colors.BG_CANVAS, size=26))

        title = QLabel(f"Table {table.label}")
        title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none; background: transparent;"
        )
        top_row.addWidget(title)
        top_row.addStretch(1)
        root.addLayout(top_row)

        badge_text, badge_bg, badge_fg = {
            TableStatus.OCCUPIED: ("Occupied", Colors.TEAL_LIGHT, Colors.TEAL_TEXT),
            TableStatus.AVAILABLE: ("Available", Colors.BG_CANVAS, Colors.TEXT_SECONDARY),
            TableStatus.NEEDS_ATTENTION: ("Needs Attention", Colors.AMBER_LIGHT, Colors.AMBER_TEXT),
        }[table.status]
        status_badge = QLabel(badge_text)
        status_badge.setStyleSheet(
            f"background-color: {badge_bg}; color: {badge_fg}; border-radius: 6px; "
            "padding: 2px 8px; font-size: 10px; font-weight: 600; border: none;"
        )
        status_badge.setFixedWidth(status_badge.sizeHint().width())
        root.addWidget(status_badge, alignment=Qt.AlignmentFlag.AlignLeft)

        if table.status == TableStatus.AVAILABLE:
            detail_text = f"{table.seats} seats"
        else:
            detail_text = f"{table.guests} / {table.seats} guests · {table.occupied_minutes} min"
        detail = QLabel(detail_text)
        detail.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; border: none; background: transparent;"
        )
        root.addWidget(detail)

        self._set_border(False, table.status)

    def _set_border(self, selected: bool, status: TableStatus) -> None:
        self._selected = selected
        if selected:
            border_color = Colors.TEAL
            border_width = 2
        elif status == TableStatus.NEEDS_ATTENTION:
            border_color = Colors.AMBER_BORDER
            border_width = 1
        else:
            border_color = Colors.BORDER
            border_width = 1
        self.setStyleSheet(
            f"QFrame#CardFrame {{ background-color: {Colors.BG_SURFACE}; "
            f"border: {border_width}px solid {border_color}; border-radius: 12px; }}"
        )

    def set_selected(self, selected: bool, status: TableStatus) -> None:
        self._set_border(selected, status)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._table_id)
        super().mouseReleaseEvent(event)


def relayout_kpi_grid(grid, cards: tuple[QWidget, ...], compact: bool) -> None:
    """Arrange 4 KPI cards in a 2x2 grid when compact or a 1x4 row when wide."""
    for card in cards:
        grid.removeWidget(card)
    cols = 2 if compact else 4
    for col in range(4):
        grid.setColumnStretch(col, 1 if col < cols else 0)
    for idx, card in enumerate(cards):
        row = idx // cols
        col = idx % cols
        grid.addWidget(card, row, col)
