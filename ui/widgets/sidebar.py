"""Shared left navigation sidebar for the 6-page CrewVision PyQt6 shell."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QFrame, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ui.theme import BrandLogoWidget, Colors, make_vector_icon

NAV_ITEMS: list[tuple[str, str, str]] = [
    ("overview", "Overview", "overview"),
    ("live_view", "Live View", "live_view"),
    ("tables", "Tables", "tables"),
    ("staff", "Staff", "staff"),
    ("analytics", "Analytics", "analytics"),
    ("settings", "Settings", "settings"),
]


class _NavButton(QPushButton):
    """Single sidebar navigation button with active/inactive vector icon state."""

    def __init__(self, page_key: str, label: str, icon_name: str, parent: QWidget | None = None) -> None:
        super().__init__(f"  {label}", parent)
        self.page_key = page_key
        self._icon_name = icon_name
        self.setCheckable(True)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setIconSize(QSize(18, 18))
        self.setMinimumHeight(36)
        self.set_active(False)

    def set_active(self, active: bool) -> None:
        self.setChecked(active)
        icon_color = Colors.TEAL_TEXT if active else Colors.TEXT_SECONDARY
        self.setIcon(make_vector_icon(self._icon_name, icon_color, size=18))
        if active:
            self.setStyleSheet(
                f"""
                QPushButton {{
                    text-align: left;
                    padding: 9px 14px;
                    border-radius: 10px;
                    background-color: {Colors.TEAL_LIGHT};
                    color: {Colors.TEAL_TEXT};
                    font-size: 13px;
                    font-weight: 600;
                    border: none;
                }}
                """
            )
        else:
            self.setStyleSheet(
                f"""
                QPushButton {{
                    text-align: left;
                    padding: 9px 14px;
                    border-radius: 10px;
                    background-color: transparent;
                    color: {Colors.TEXT_SECONDARY};
                    font-size: 13px;
                    font-weight: 500;
                    border: none;
                }}
                QPushButton:hover {{
                    background-color: {Colors.BG_CANVAS};
                    color: {Colors.TEXT_PRIMARY};
                }}
                """
            )


class SidebarWidget(QFrame):
    """Fixed-width left navigation rail connecting all 6 CrewVision views."""

    page_selected = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SidebarFrame")
        self.setFixedWidth(206)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 14, 12, 12)
        layout.setSpacing(6)

        self._logo = BrandLogoWidget()
        layout.addWidget(self._logo)
        layout.addSpacing(8)

        # Scrollable upper navigation container so primary items remain accessible on compact screens
        nav_scroll = QScrollArea()
        nav_scroll.setObjectName("NavScroll")
        nav_scroll.setWidgetResizable(True)
        nav_scroll.setFrameShape(QFrame.Shape.NoFrame)
        nav_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        nav_scroll.setStyleSheet("QScrollArea#NavScroll { background: transparent; border: none; }")

        nav_container = QWidget()
        nav_container.setObjectName("NavContainer")
        nav_container.setStyleSheet("QWidget#NavContainer { background: transparent; }")
        nav_layout = QVBoxLayout(nav_container)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(4)
        nav_scroll.setWidget(nav_container)

        self._buttons: dict[str, _NavButton] = {}
        for key, label, icon_name in NAV_ITEMS:
            btn = _NavButton(key, label, icon_name)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_button_clicked(k))
            self._buttons[key] = btn

            if key == "settings":
                nav_layout.addStretch(1)
                layout.addWidget(nav_scroll, stretch=1)
                divider = QFrame()
                divider.setFixedHeight(1)
                divider.setStyleSheet(f"background-color: {Colors.BORDER}; border: none;")
                layout.addWidget(divider)
                layout.addSpacing(4)
                layout.addWidget(btn)
            else:
                nav_layout.addWidget(btn)

        layout.addSpacing(4)
        footer = QLabel("Semester 1 · Prototype")
        footer.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; padding-left: 14px; border: none;"
        )
        layout.addWidget(footer)

        self.set_current_page("overview")

    def _on_button_clicked(self, key: str) -> None:
        self.set_current_page(key)
        self.page_selected.emit(key)

    def set_current_page(self, key: str) -> None:
        """Highlight the active navigation button by route key."""
        for btn_key, btn in self._buttons.items():
            btn.set_active(btn_key == key)
