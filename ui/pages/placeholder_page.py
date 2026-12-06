"""Placeholder page widget for teammate-owned views pending integration."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ui.theme import Colors
from ui.widgets.cards import CardFrame, IconBadge


class PlaceholderPage(QWidget):
    """Non-crashing stub view indicating page owner and integration slot."""

    def __init__(
        self,
        title: str,
        subtitle: str,
        owner: str,
        icon_name: str,
        ticket: str = "APP-01",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub_lbl = QLabel(subtitle)
        sub_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        root.addWidget(title_lbl)
        root.addWidget(sub_lbl)

        card = CardFrame()
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(32, 36, 32, 36)
        card_layout.setSpacing(12)
        card_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        badge = IconBadge(icon_name, Colors.TEAL, Colors.TEAL_LIGHT, size=54)
        card_layout.addWidget(badge, alignment=Qt.AlignmentFlag.AlignCenter)

        heading = QLabel(f"{title} Interface Slot ({ticket})")
        heading.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 600; border: none;")
        card_layout.addWidget(heading, alignment=Qt.AlignmentFlag.AlignCenter)

        desc = QLabel(
            f"Assigned to {owner}.\n"
            "Register the concrete page widget via CrewVisionMainWindow.set_page() once ready."
        )
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desc.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px; border: none;")
        card_layout.addWidget(desc, alignment=Qt.AlignmentFlag.AlignCenter)

        root.addWidget(card)
        root.addStretch(1)
