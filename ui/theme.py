"""Shared design tokens, QSS theme, and vector icon/logo rendering for CrewVision."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QWidget


def ensure_app_fonts() -> None:
    """Register Windows Segoe UI font files when running on fontless QPA plugins like offscreen."""
    if "Segoe UI" in QFontDatabase.families():
        return
    fonts_dir = Path(r"C:\Windows\Fonts")
    for filename in ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf", "seguisb.ttf"):
        candidate = fonts_dir / filename
        if candidate.exists():
            QFontDatabase.addApplicationFont(str(candidate))


class Colors:
    """Central color palette aligned with CrewVision UI mockups."""

    BG_CANVAS = "#F6F8FA"
    BG_SURFACE = "#FFFFFF"
    BG_SUBTLE = "#F8FAFC"
    BORDER = "#E2E8F0"
    BORDER_STRONG = "#CBD5E1"

    TEXT_PRIMARY = "#0F172A"
    TEXT_SECONDARY = "#475569"
    TEXT_MUTED = "#64748B"

    TEAL = "#0F9D8A"
    TEAL_HOVER = "#0B8474"
    TEAL_TEXT = "#0F766E"
    TEAL_LIGHT = "#E6F7F4"
    TEAL_SOFT = "#CCFBF1"
    TEAL_BORDER = "#99E2D6"

    BRAND_BLUE = "#0052FF"
    BRAND_NAVY = "#0A1633"

    BLUE = "#2563EB"
    BLUE_LIGHT = "#EFF6FF"
    BLUE_BORDER = "#BFDBFE"

    AMBER = "#D97706"
    AMBER_FILL = "#F59E0B"
    AMBER_LIGHT = "#FEF3C7"
    AMBER_SOFT = "#FFFBEB"
    AMBER_BORDER = "#FDE68A"
    AMBER_TEXT = "#92400E"

    RED = "#DC2626"
    RED_FILL = "#EF4444"
    RED_LIGHT = "#FEE2E2"
    RED_SOFT = "#FEF2F2"
    RED_BORDER = "#FECACA"
    RED_TEXT = "#991B1B"

    CYAN_RING = "#06B6D4"
    GRAY_TABLE = "#E5E7EB"
    GRAY_CHAIR = "#CBD5E1"
    FLOOR_WOOD = "#F1EAE0"
    FLOOR_WALL = "#334155"
    FLOOR_COUNTER = "#E2E8F0"
    FLOOR_KITCHEN = "#CBD5E1"


APP_STYLESHEET = f"""
QMainWindow, QWidget#MainCanvas {{
    background-color: {Colors.BG_CANVAS};
    color: {Colors.TEXT_PRIMARY};
    font-family: "Segoe UI", "Inter", sans-serif;
}}

QScrollArea {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background: #CBD5E1;
    border-radius: 4px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background: #94A3B8;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QComboBox {{
    background-color: {Colors.BG_SURFACE};
    color: {Colors.TEXT_PRIMARY};
    border: 1px solid {Colors.BORDER};
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 500;
    min-height: 20px;
}}

QComboBox:hover {{
    border-color: {Colors.BORDER_STRONG};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox QAbstractItemView {{
    background-color: {Colors.BG_SURFACE};
    color: {Colors.TEXT_PRIMARY};
    border: 1px solid {Colors.BORDER};
    selection-background-color: {Colors.TEAL_LIGHT};
    selection-color: {Colors.TEAL_TEXT};
}}

QPushButton#OutlineButton {{
    background-color: {Colors.BG_SURFACE};
    color: {Colors.TEAL_TEXT};
    border: 1px solid {Colors.TEAL_BORDER};
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 600;
}}

QPushButton#OutlineButton:hover {{
    background-color: {Colors.TEAL_LIGHT};
    border-color: {Colors.TEAL};
}}

QPushButton#OutlineButton:pressed {{
    background-color: {Colors.TEAL_SOFT};
}}

QPushButton#PrimaryButton {{
    background-color: {Colors.TEAL};
    color: #FFFFFF;
    border: 1px solid {Colors.TEAL};
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 600;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {Colors.TEAL_HOVER};
    border-color: {Colors.TEAL_HOVER};
}}

QPushButton#PrimaryButton:pressed {{
    background-color: {Colors.TEAL_TEXT};
}}

QLineEdit {{
    background-color: {Colors.BG_SURFACE};
    color: {Colors.TEXT_PRIMARY};
    border: 1px solid {Colors.BORDER};
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 13px;
}}

QLineEdit:focus {{
    border-color: {Colors.TEAL};
}}

QFrame#CardFrame {{
    background-color: {Colors.BG_SURFACE};
    border: 1px solid {Colors.BORDER};
    border-radius: 12px;
}}

QFrame#SidebarFrame {{
    background-color: {Colors.BG_SURFACE};
    border-right: 1px solid {Colors.BORDER};
}}

QFrame#FooterBanner {{
    background-color: #EEFBF8;
    border: 1px solid {Colors.TEAL_BORDER};
    border-radius: 10px;
}}
"""


def paint_vector_icon(
    painter: QPainter,
    icon_name: str,
    rect: QRectF,
    color: QColor,
    stroke_width: float = 1.8,
) -> None:
    """Render a crisp minimalist vector icon inside ``rect``."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(color, stroke_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
    cx, cy = x + w * 0.5, y + h * 0.5

    if icon_name == "overview":
        # 2x2 rounded dashboard tiles
        cell = w * 0.34
        gap = w * 0.12
        ox = x + w * 0.1
        oy = y + h * 0.1
        for r in range(2):
            for c in range(2):
                painter.drawRoundedRect(
                    QRectF(ox + c * (cell + gap), oy + r * (cell + gap), cell, cell),
                    2.0,
                    2.0,
                )
    elif icon_name == "live_view":
        # Video camera body + lens triangle
        body = QRectF(x + w * 0.08, y + h * 0.24, w * 0.58, h * 0.52)
        painter.drawRoundedRect(body, 2.5, 2.5)
        lens = QPainterPath()
        lens.moveTo(x + w * 0.68, y + h * 0.40)
        lens.lineTo(x + w * 0.92, y + h * 0.26)
        lens.lineTo(x + w * 0.92, y + h * 0.74)
        lens.lineTo(x + w * 0.68, y + h * 0.60)
        lens.closeSubpath()
        painter.drawPath(lens)
    elif icon_name == "tables":
        # Top tabletop + 2 legs + cross brace
        painter.drawRoundedRect(QRectF(x + w * 0.12, y + h * 0.24, w * 0.76, h * 0.16), 1.5, 1.5)
        painter.drawLine(QPointF(x + w * 0.24, y + h * 0.40), QPointF(x + w * 0.24, y + h * 0.80))
        painter.drawLine(QPointF(x + w * 0.76, y + h * 0.40), QPointF(x + w * 0.76, y + h * 0.80))
        painter.drawLine(QPointF(x + w * 0.24, y + h * 0.56), QPointF(x + w * 0.76, y + h * 0.56))
    elif icon_name in ("staff", "people"):
        # Primary person + secondary person silhouette
        painter.drawEllipse(QRectF(x + w * 0.22, y + h * 0.16, w * 0.28, h * 0.28))
        arc1 = QPainterPath()
        arc1.moveTo(x + w * 0.10, y + h * 0.82)
        arc1.quadTo(x + w * 0.36, y + h * 0.52, x + w * 0.62, y + h * 0.82)
        painter.drawPath(arc1)
        painter.drawEllipse(QRectF(x + w * 0.56, y + h * 0.24, w * 0.22, h * 0.22))
        arc2 = QPainterPath()
        arc2.moveTo(x + w * 0.64, y + h * 0.62)
        arc2.quadTo(x + w * 0.80, y + h * 0.58, x + w * 0.90, y + h * 0.80)
        painter.drawPath(arc2)
    elif icon_name == "person":
        painter.drawEllipse(QRectF(x + w * 0.32, y + h * 0.15, w * 0.36, h * 0.36))
        arc = QPainterPath()
        arc.moveTo(x + w * 0.18, y + h * 0.84)
        arc.quadTo(x + w * 0.50, y + h * 0.52, x + w * 0.82, y + h * 0.84)
        painter.drawPath(arc)
    elif icon_name == "analytics":
        # Three vertical bars
        painter.drawLine(QPointF(x + w * 0.22, y + h * 0.82), QPointF(x + w * 0.22, y + h * 0.52))
        painter.drawLine(QPointF(x + w * 0.50, y + h * 0.82), QPointF(x + w * 0.50, y + h * 0.22))
        painter.drawLine(QPointF(x + w * 0.78, y + h * 0.82), QPointF(x + w * 0.78, y + h * 0.38))
    elif icon_name == "settings":
        painter.drawEllipse(QRectF(x + w * 0.33, y + h * 0.33, w * 0.34, h * 0.34))
        for deg in range(0, 360, 45):
            import math

            rad = math.radians(deg)
            p1 = QPointF(cx + math.cos(rad) * w * 0.28, cy + math.sin(rad) * h * 0.28)
            p2 = QPointF(cx + math.cos(rad) * w * 0.42, cy + math.sin(rad) * h * 0.42)
            painter.drawLine(p1, p2)
    elif icon_name == "warning":
        tri = QPainterPath()
        tri.moveTo(cx, y + h * 0.14)
        tri.lineTo(x + w * 0.90, y + h * 0.84)
        tri.lineTo(x + w * 0.10, y + h * 0.84)
        tri.closeSubpath()
        painter.drawPath(tri)
        painter.drawLine(QPointF(cx, y + h * 0.40), QPointF(cx, y + h * 0.60))
        painter.drawPoint(QPointF(cx, y + h * 0.72))
    elif icon_name == "clock":
        painter.drawEllipse(QRectF(x + w * 0.12, y + h * 0.12, w * 0.76, h * 0.76))
        painter.drawLine(QPointF(cx, cy), QPointF(cx, y + h * 0.28))
        painter.drawLine(QPointF(cx, cy), QPointF(x + w * 0.68, cy + h * 0.08))
    elif icon_name == "service":
        # Service cloche dome + base tray
        dome = QPainterPath()
        dome.moveTo(x + w * 0.16, y + h * 0.68)
        dome.arcTo(QRectF(x + w * 0.16, y + h * 0.30, w * 0.68, h * 0.76), 180, -180)
        painter.drawPath(dome)
        painter.drawLine(QPointF(x + w * 0.10, y + h * 0.74), QPointF(x + w * 0.90, y + h * 0.74))
        painter.drawLine(QPointF(cx, y + h * 0.22), QPointF(cx, y + h * 0.30))
    elif icon_name == "calendar":
        painter.drawRoundedRect(QRectF(x + w * 0.14, y + h * 0.22, w * 0.72, h * 0.64), 2.0, 2.0)
        painter.drawLine(QPointF(x + w * 0.14, y + h * 0.42), QPointF(x + w * 0.86, y + h * 0.42))
        painter.drawLine(QPointF(x + w * 0.34, y + h * 0.12), QPointF(x + w * 0.34, y + h * 0.28))
        painter.drawLine(QPointF(x + w * 0.66, y + h * 0.12), QPointF(x + w * 0.66, y + h * 0.28))
    elif icon_name == "location":
        # Map pin contour + center dot
        r = w * 0.27
        pin_cy = y + h * 0.38
        pin = QPainterPath()
        pin.moveTo(cx - r, pin_cy)
        pin.arcTo(QRectF(cx - r, pin_cy - r, 2 * r, 2 * r), 180.0, -180.0)
        pin.quadTo(cx + r, y + h * 0.64, cx, y + h * 0.88)
        pin.quadTo(cx - r, y + h * 0.64, cx - r, pin_cy)
        painter.drawPath(pin)
        ir = w * 0.10
        painter.drawEllipse(QRectF(cx - ir, pin_cy - ir, 2 * ir, 2 * ir))
    elif icon_name == "export":
        painter.drawLine(QPointF(cx, y + h * 0.14), QPointF(cx, y + h * 0.64))
        painter.drawLine(QPointF(cx - w * 0.18, y + h * 0.46), QPointF(cx, y + h * 0.64))
        painter.drawLine(QPointF(cx + w * 0.18, y + h * 0.46), QPointF(cx, y + h * 0.64))
        tray = QPainterPath()
        tray.moveTo(x + w * 0.16, y + h * 0.64)
        tray.lineTo(x + w * 0.16, y + h * 0.84)
        tray.lineTo(x + w * 0.84, y + h * 0.84)
        tray.lineTo(x + w * 0.84, y + h * 0.64)
        painter.drawPath(tray)
    elif icon_name == "walking":
        painter.drawEllipse(QRectF(cx - w * 0.04, y + h * 0.12, w * 0.22, h * 0.22))
        painter.drawLine(QPointF(cx + w * 0.04, y + h * 0.36), QPointF(cx - w * 0.04, y + h * 0.60))
        painter.drawLine(QPointF(cx - w * 0.18, y + h * 0.50), QPointF(cx + w * 0.02, y + h * 0.40))
        painter.drawLine(QPointF(cx + w * 0.02, y + h * 0.40), QPointF(cx + w * 0.24, y + h * 0.52))
        painter.drawLine(QPointF(cx - w * 0.04, y + h * 0.60), QPointF(cx - w * 0.22, y + h * 0.86))
        painter.drawLine(QPointF(cx - w * 0.04, y + h * 0.60), QPointF(cx + w * 0.18, y + h * 0.86))
    elif icon_name == "layers":
        top = QPainterPath()
        top.moveTo(cx, y + h * 0.14)
        top.lineTo(x + w * 0.86, y + h * 0.34)
        top.lineTo(cx, y + h * 0.54)
        top.lineTo(x + w * 0.14, y + h * 0.34)
        top.closeSubpath()
        painter.drawPath(top)
        mid = QPainterPath()
        mid.moveTo(x + w * 0.14, y + h * 0.54)
        mid.lineTo(cx, y + h * 0.72)
        mid.lineTo(x + w * 0.86, y + h * 0.54)
        painter.drawPath(mid)
        bot = QPainterPath()
        bot.moveTo(x + w * 0.14, y + h * 0.70)
        bot.lineTo(cx, y + h * 0.88)
        bot.lineTo(x + w * 0.86, y + h * 0.70)
        painter.drawPath(bot)
    elif icon_name == "search":
        painter.drawEllipse(QRectF(x + w * 0.14, y + h * 0.14, w * 0.52, h * 0.52))
        painter.drawLine(QPointF(x + w * 0.59, y + h * 0.59), QPointF(x + w * 0.86, y + h * 0.86))
    elif icon_name == "plus":
        painter.drawLine(QPointF(cx, y + h * 0.20), QPointF(cx, y + h * 0.80))
        painter.drawLine(QPointF(x + w * 0.20, cy), QPointF(x + w * 0.80, cy))

    painter.restore()


def make_vector_icon(icon_name: str, color_hex: str, size: int = 18) -> QIcon:
    """Create a ``QIcon`` rendered at 2x resolution for crisp HiDPI display."""
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)
    painter = QPainter(pm)
    paint_vector_icon(painter, icon_name, QRectF(1.0, 1.0, size - 2.0, size - 2.0), QColor(color_hex))
    painter.end()
    return QIcon(pm)


class BrandLogoWidget(QWidget):
    """Geometric CrewVision CV mark paired with the CrewVision wordmark."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(40)
        self.setFixedHeight(42)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Geometric C bracket + V checkmark (inspired by Plan/CrewVision geometric CV logo.png)
        ox, oy = 4.0, 7.0
        c_pen = QPen(
            QColor(Colors.BRAND_BLUE),
            4.2,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(c_pen)
        c_path = QPainterPath()
        c_path.moveTo(ox + 15.0, oy + 2.0)
        c_path.lineTo(ox + 6.0, oy + 2.0)
        c_path.quadTo(ox, oy + 2.0, ox, oy + 9.0)
        c_path.lineTo(ox, oy + 19.0)
        c_path.quadTo(ox, oy + 26.0, ox + 6.0, oy + 26.0)
        c_path.lineTo(ox + 14.0, oy + 26.0)
        painter.drawPath(c_path)

        v_pen = QPen(
            QColor(Colors.BRAND_BLUE),
            3.8,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(v_pen)
        v_path = QPainterPath()
        v_path.moveTo(ox + 9.5, oy + 12.5)
        v_path.lineTo(ox + 16.5, oy + 23.0)
        v_path.lineTo(ox + 28.5, oy + 9.0)
        painter.drawPath(v_path)

        # Signature navy dot above the V tip
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(Colors.BRAND_NAVY))
        painter.drawEllipse(QRectF(ox + 21.5, oy - 1.5, 6.0, 6.0))

        # Wordmark
        font = QFont("Segoe UI", 15, QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(Colors.BRAND_NAVY))
        painter.drawText(
            QRectF(ox + 38.0, 0.0, self.width() - (ox + 40.0), self.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "CrewVision",
        )
        painter.end()
