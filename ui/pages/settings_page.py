"""Settings page for Stream Source selection, CV camera config, and upcoming 2D Mapping."""

from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ui.theme import Colors
from ui.widgets.cards import CardFrame, CleanComboBox, IconBadge, StatusPill
from ui.widgets.simple_stream_window import SimpleStreamGeneratorWindow

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "vision" / "config.json"


class _SourceTagCard(QFrame):
    """Clickable tag card for choosing between CV Team VisionEngine and Simple Stream Generator."""

    clicked = pyqtSignal()

    def __init__(
        self,
        title: str,
        subtitle: str,
        badge_text: str,
        icon_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._selected = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        self._icon = IconBadge(icon_name, Colors.TEAL, Colors.TEAL_LIGHT, size=40)
        layout.addWidget(self._icon, alignment=Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self._title_lbl = QLabel(title)
        self._title_lbl.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 14px; font-weight: 700; border: none; background: transparent;"
        )
        self._badge = QLabel(badge_text)
        self._badge.setStyleSheet(
            f"background-color: {Colors.BG_CANVAS}; color: {Colors.TEXT_SECONDARY}; "
            "border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600; border: none;"
        )
        top_row.addWidget(self._title_lbl)
        top_row.addWidget(self._badge)
        top_row.addStretch(1)

        self._sub_lbl = QLabel(subtitle)
        self._sub_lbl.setWordWrap(True)
        self._sub_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none; background: transparent;"
        )

        text_col.addLayout(top_row)
        text_col.addWidget(self._sub_lbl)
        layout.addLayout(text_col, stretch=1)

        self._state_lbl = QLabel("Select")
        layout.addWidget(self._state_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.set_selected(False)

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        if selected:
            self.setStyleSheet(
                f"QFrame {{ background-color: {Colors.TEAL_LIGHT}; border: 2px solid {Colors.TEAL}; border-radius: 12px; }}"
            )
            self._state_lbl.setText("● Active")
            self._state_lbl.setStyleSheet(
                f"color: {Colors.TEAL_TEXT}; font-size: 12px; font-weight: 700; border: none; background: transparent;"
            )
        else:
            self.setStyleSheet(
                f"QFrame {{ background-color: {Colors.BG_SURFACE}; border: 1px solid {Colors.BORDER}; border-radius: 12px; }}"
                f"QFrame:hover {{ border-color: {Colors.BORDER_STRONG}; background-color: {Colors.BG_SUBTLE}; }}"
            )
            self._state_lbl.setText("Select")
            self._state_lbl.setStyleSheet(
                f"color: {Colors.TEXT_MUTED}; font-size: 12px; font-weight: 600; border: none; background: transparent;"
            )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class SettingsPage(QWidget):
    """Abdullah's Settings page controlling Stream Source (CV Team vs Simple Generator) and 2D setup."""

    stream_source_changed = pyqtSignal(str)  # "cv_engine" | "simple_generator"
    generator_scene_ready = pyqtSignal(object)

    def __init__(self, config_path: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MainCanvas")
        self._config_path = config_path or _DEFAULT_CONFIG_PATH
        self._source_mode = "cv_engine"
        self._generator_window: SimpleStreamGeneratorWindow | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        body = QWidget()
        body.setObjectName("MainCanvas")
        scroll.setWidget(body)

        self._root = QVBoxLayout(body)
        self._root.setContentsMargins(20, 14, 20, 20)
        self._root.setSpacing(14)

        self._build_header()
        self._build_stream_source_section()
        self._build_2d_mapping_placeholder()
        self._root.addStretch(1)

        self._load_config()
        self._apply_source_mode("cv_engine", open_generator=False)

    def _build_header(self) -> None:
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Settings")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 22px; font-weight: 700;")
        sub = QLabel("Stream source routing, camera configuration, and 2D floor calibration")
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 13px;")
        title_col.addWidget(title)
        title_col.addWidget(sub)
        header.addLayout(title_col)
        header.addStretch(1)

        self._active_pill = StatusPill("● Source: CV Team Engine", active=True)
        header.addWidget(self._active_pill)

        self._root.addLayout(header)

    def _build_stream_source_section(self) -> None:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        sec_title = QLabel("1. Stream Source")
        sec_title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;")
        sec_sub = QLabel(
            "Choose where Scene streams come from. External camera or video inputs pass through the CV Team's "
            "VisionEngine; selecting Simple Stream Generator opens a 15 Scenes/sec test GUI."
        )
        sec_sub.setWordWrap(True)
        sec_sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        layout.addWidget(sec_title)
        layout.addWidget(sec_sub)

        # Two source tag cards
        tags_row = QHBoxLayout()
        tags_row.setSpacing(12)

        self._cv_tag = _SourceTagCard(
            "CV Team VisionEngine",
            "Passes RTSP camera or local video file through the CV Team detection & tracking pipeline.",
            "External Input → CV Team",
            "live_view",
        )
        self._cv_tag.clicked.connect(lambda: self._apply_source_mode("cv_engine", open_generator=False))

        self._gen_tag = _SourceTagCard(
            "Simple Stream Generator",
            "Opens a separate 2-table + 2-staff GUI emitting 15 Scenes/sec directly for App-team testing.",
            "15 FPS Test Bench",
            "tables",
        )
        self._gen_tag.clicked.connect(lambda: self._apply_source_mode("simple_generator", open_generator=True))

        tags_row.addWidget(self._cv_tag, stretch=1)
        tags_row.addWidget(self._gen_tag, stretch=1)
        layout.addLayout(tags_row)

        # CV Team Input Config panel (active when source == cv_engine)
        self._cv_panel = QFrame()
        self._cv_panel.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_SUBTLE}; border: 1px solid {Colors.BORDER}; border-radius: 10px; }}"
        )
        cv_layout = QVBoxLayout(self._cv_panel)
        cv_layout.setContentsMargins(16, 14, 16, 14)
        cv_layout.setSpacing(10)

        cv_hdr = QLabel("CV Team Input Configuration (vision/config.json)")
        cv_hdr.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 700; border: none;")
        cv_layout.addWidget(cv_hdr)

        form = QFormLayout()
        form.setSpacing(8)

        self._input_type_combo = CleanComboBox()
        self._input_type_combo.addItems(["RTSP Camera Stream", "Local Video File (→ CV Team)"])
        self._input_type_combo.currentTextChanged.connect(self._on_cv_input_type_changed)
        form.addRow("Input Type:", self._input_type_combo)

        self._zone_spin = QSpinBox()
        self._zone_spin.setRange(1, 9999)
        self._zone_spin.setValue(51)
        form.addRow("Zone ID:", self._zone_spin)

        self._ip_edit = QLineEdit("192.168.1.100")
        self._port_spin = QSpinBox()
        self._port_spin.setRange(1, 65535)
        self._port_spin.setValue(554)
        self._stream_edit = QLineEdit("stream1")
        self._user_edit = QLineEdit("admin")
        self._pass_edit = QLineEdit("password")
        self._pass_edit.setEchoMode(QLineEdit.EchoMode.Password)

        form.addRow("Camera IP:", self._ip_edit)
        form.addRow("RTSP Port:", self._port_spin)
        form.addRow("Stream Name:", self._stream_edit)
        form.addRow("Username:", self._user_edit)
        form.addRow("Password:", self._pass_edit)

        video_row = QHBoxLayout()
        video_row.setSpacing(8)
        self._video_path_edit = QLineEdit()
        self._video_path_edit.setPlaceholderText("Select an .mp4 / .avi video to pass to CV Team...")
        browse_btn = QPushButton("Browse")
        browse_btn.setObjectName("OutlineButton")
        browse_btn.clicked.connect(self._on_browse_video)
        video_row.addWidget(self._video_path_edit, stretch=1)
        video_row.addWidget(browse_btn)
        self._video_row_widget = QWidget()
        self._video_row_widget.setLayout(video_row)
        form.addRow("Video File:", self._video_row_widget)

        cv_layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        save_btn = QPushButton("Save Camera Config")
        save_btn.setObjectName("PrimaryButton")
        save_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        save_btn.clicked.connect(self._save_config)
        btn_row.addWidget(save_btn)
        cv_layout.addLayout(btn_row)

        layout.addWidget(self._cv_panel)

        # Simple Generator active panel
        self._gen_panel = QFrame()
        self._gen_panel.setStyleSheet(
            f"QFrame {{ background-color: {Colors.TEAL_LIGHT}; border: 1px solid {Colors.TEAL_BORDER}; border-radius: 10px; }}"
        )
        gp_layout = QHBoxLayout(self._gen_panel)
        gp_layout.setContentsMargins(16, 12, 16, 12)
        gp_layout.setSpacing(12)

        gp_lbl = QLabel(
            "Simple Stream Generator is selected (15 Scenes/sec). "
            "Use the generator window to test Right Table (2 persons), Left Table (1 person), and 2 walking staff."
        )
        gp_lbl.setWordWrap(True)
        gp_lbl.setStyleSheet(f"color: {Colors.TEAL_TEXT}; font-size: 12px; font-weight: 500; border: none;")
        gp_layout.addWidget(gp_lbl, stretch=1)

        open_gen_btn = QPushButton("Open Generator Window")
        open_gen_btn.setObjectName("PrimaryButton")
        open_gen_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        open_gen_btn.clicked.connect(self.open_generator_window)
        gp_layout.addWidget(open_gen_btn)

        layout.addWidget(self._gen_panel)
        self._root.addWidget(card)

    def _build_2d_mapping_placeholder(self) -> None:
        card = CardFrame()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)

        title = QLabel("2. 2D Floor Mapping & Table Calibration (Next Step)")
        title.setStyleSheet(f"color: {Colors.TEXT_PRIMARY}; font-size: 16px; font-weight: 700; border: none;")
        sub = QLabel(
            "Reserved for 4-point floor homography calibration, real-world dimensions (meters), and table zone setup."
        )
        sub.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 12px; border: none;")
        layout.addWidget(title)
        layout.addWidget(sub)

        self._root.addWidget(card)

    def _on_cv_input_type_changed(self, text: str) -> None:
        is_video = "Video" in text
        self._video_row_widget.setEnabled(is_video)

    def _on_browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File for CV Team",
            "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)",
        )
        if path:
            self._video_path_edit.setText(path)

    def _apply_source_mode(self, mode: str, open_generator: bool) -> None:
        self._source_mode = mode
        is_gen = mode == "simple_generator"
        self._cv_tag.set_selected(not is_gen)
        self._gen_tag.set_selected(is_gen)
        self._cv_panel.setVisible(not is_gen)
        self._gen_panel.setVisible(is_gen)

        if is_gen:
            self._active_pill.set_state("● Source: Simple Generator (15 FPS)", True)
            if open_generator:
                self.open_generator_window()
        else:
            self._active_pill.set_state("● Source: CV Team Engine", True)

        self.stream_source_changed.emit(mode)

    def open_generator_window(self) -> SimpleStreamGeneratorWindow:
        """Open (or focus) the secondary Simple Stream Generator GUI window."""
        if self._generator_window is None:
            self._generator_window = SimpleStreamGeneratorWindow()
            self._generator_window.scene_generated.connect(self.generator_scene_ready.emit)
        self._generator_window.show()
        self._generator_window.raise_()
        self._generator_window.activateWindow()
        return self._generator_window

    def source_mode(self) -> str:
        """Return currently selected stream source ('cv_engine' or 'simple_generator')."""
        return self._source_mode

    def _load_config(self) -> None:
        if not self._config_path.exists():
            return
        try:
            data = json.loads(self._config_path.read_text(encoding="utf-8"))
        except Exception:
            return
        zones = data.get("zones") or []
        if zones:
            z0 = zones[0]
            self._zone_spin.setValue(int(z0.get("zone_id", 51)))
            self._ip_edit.setText(str(z0.get("camera_ip", "192.168.1.100")))
            self._port_spin.setValue(int(z0.get("camera_port", 554)))
            self._stream_edit.setText(str(z0.get("stream", "stream1")))
        self._user_edit.setText(str(data.get("username", "admin")))
        self._pass_edit.setText(str(data.get("password", "password")))
        if data.get("video_path"):
            self._video_path_edit.setText(str(data["video_path"]))
        self._on_cv_input_type_changed(self._input_type_combo.currentText())

    def _save_config(self) -> None:
        data: dict = {}
        if self._config_path.exists():
            try:
                data = json.loads(self._config_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        zones = data.get("zones") or [{}]
        zones[0].update(
            {
                "zone_id": self._zone_spin.value(),
                "camera_ip": self._ip_edit.text().strip(),
                "camera_port": self._port_spin.value(),
                "stream": self._stream_edit.text().strip(),
            }
        )
        data["zones"] = zones
        data["username"] = self._user_edit.text().strip()
        data["password"] = self._pass_edit.text()
        data["stream_source"] = self._source_mode
        if self._video_path_edit.text().strip():
            data["video_path"] = self._video_path_edit.text().strip()

        self._config_path.write_text(json.dumps(data, indent=4), encoding="utf-8")
        QMessageBox.information(self, "Settings Saved", f"Configuration saved to:\n{self._config_path}")
