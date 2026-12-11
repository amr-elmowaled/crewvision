"""2D Floor Homography Mapper converting camera pixel boxes to floor meters and normalized coordinates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


class FloorMapper:
    """Projects 2D camera bounding boxes onto a calibrated 2D floor plane (meters & [0, 1])."""

    def __init__(
        self,
        floor_width_m: float = 8.0,
        floor_height_m: float = 6.0,
        ema_alpha: float = 0.35,
    ) -> None:
        self.floor_width_m = max(0.5, float(floor_width_m))
        self.floor_height_m = max(0.5, float(floor_height_m))
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))

        self.camera_points: list[list[float]] = []
        self.H: np.ndarray | None = None

        self._smoothed_pos: dict[int, tuple[float, float]] = {}
        self._expected_heights: dict[int, float] = {}

    def is_calibrated(self) -> bool:
        return self.H is not None

    def calibrate(
        self,
        camera_points: Sequence[Sequence[float]],
        floor_width_m: float,
        floor_height_m: float,
    ) -> np.ndarray:
        """Compute homography H from 4+ camera floor corners (TL, TR, BR, BL -> meters)."""
        if len(camera_points) < 4:
            raise ValueError("At least 4 camera points are required for homography calibration.")

        self.floor_width_m = max(0.5, float(floor_width_m))
        self.floor_height_m = max(0.5, float(floor_height_m))
        self.camera_points = [[float(p[0]), float(p[1])] for p in camera_points[:4]]

        src = np.array(self.camera_points, dtype=np.float32)
        # Map camera points to floor meters: (0, D), (W, D), (W, 0), (0, 0) or user order
        dst = np.array(
            [
                [0.0, self.floor_height_m],
                [self.floor_width_m, self.floor_height_m],
                [self.floor_width_m, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )
        H, _ = cv2.findHomography(src, dst, method=0)
        if H is None:
            raise ValueError("Could not compute homography matrix from selected points.")
        self.H = H.astype(np.float64)
        self.reset_tracking_state()
        return self.H

    def reset_tracking_state(self) -> None:
        self._smoothed_pos.clear()
        self._expected_heights.clear()

    def extract_foot_point(
        self,
        coordinates: Sequence[float],
        dimensions: Sequence[float],
        track_id: int | None = None,
    ) -> tuple[float, float]:
        """Return bottom-center pixel (u, v), with partial-occlusion height fallback."""
        x, y = float(coordinates[0]), float(coordinates[1])
        w, h = float(dimensions[0]), float(dimensions[1])

        if track_id is not None and h > 10.0:
            prev_h = self._expected_heights.get(track_id)
            if prev_h is None:
                self._expected_heights[track_id] = h
            elif h < prev_h * 0.70:
                # Legs likely occluded behind a table: use expected full height
                h = prev_h
            else:
                self._expected_heights[track_id] = 0.85 * prev_h + 0.15 * h

        return x + w * 0.5, y + h

    def project_to_meters(self, foot_uv: tuple[float, float]) -> tuple[float, float]:
        """Project a camera pixel (u, v) to 2D floor coordinates (x_m, y_m) in meters."""
        if self.H is None:
            raise RuntimeError("FloorMapper is not calibrated yet.")
        pt = np.array([[[float(foot_uv[0]), float(foot_uv[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H.astype(np.float32))[0][0]
        return float(mapped[0]), float(mapped[1])

    def smooth_position(self, track_id: int, x_m: float, y_m: float) -> tuple[float, float]:
        """Apply EMA smoothing per track_id to suppress 15 FPS bbox jitter."""
        if track_id not in self._smoothed_pos:
            self._smoothed_pos[track_id] = (x_m, y_m)
            return x_m, y_m
        px, py = self._smoothed_pos[track_id]
        a = self.ema_alpha
        sx = a * x_m + (1.0 - a) * px
        sy = a * y_m + (1.0 - a) * py
        self._smoothed_pos[track_id] = (sx, sy)
        return sx, sy

    def project_to_normalized(self, x_m: float, y_m: float, clamp: bool = True) -> tuple[float, float]:
        """Convert floor meters (x_m, y_m) to normalized [0.0, 1.0] (top-left origin for UI)."""
        nx = x_m / self.floor_width_m
        # Invert Y so Y=floor_height_m (far wall) is at top (0.0) and Y=0 (near camera) is at bottom (1.0)
        ny = 1.0 - (y_m / self.floor_height_m)
        if clamp:
            nx = max(0.0, min(1.0, nx))
            ny = max(0.0, min(1.0, ny))
        return nx, ny

    def map_detection(
        self,
        coordinates: Sequence[float],
        dimensions: Sequence[float],
        track_id: int | None = None,
        smooth: bool = True,
    ) -> tuple[float, float, float, float]:
        """Map a detection bbox to (x_m, y_m, norm_x, norm_y)."""
        u, v = self.extract_foot_point(coordinates, dimensions, track_id=track_id)
        xm, ym = self.project_to_meters((u, v))
        if smooth and track_id is not None:
            xm, ym = self.smooth_position(track_id, xm, ym)
        nx, ny = self.project_to_normalized(xm, ym, clamp=True)
        return xm, ym, nx, ny

    def save_to_config(self, config_path: Path) -> None:
        """Persist calibration points and floor dimensions into vision/config.json."""
        data: dict = {}
        if config_path.exists():
            try:
                data = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data["calibration"] = {
            "camera_points": self.camera_points,
            "floor_width_m": self.floor_width_m,
            "floor_height_m": self.floor_height_m,
        }
        config_path.write_text(json.dumps(data, indent=4), encoding="utf-8")

    def load_from_config(self, config_path: Path) -> bool:
        """Load calibration from vision/config.json if present."""
        if not config_path.exists():
            return False
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            cal = data.get("calibration")
            if not cal or len(cal.get("camera_points", [])) < 4:
                return False
            self.calibrate(
                cal["camera_points"],
                float(cal.get("floor_width_m", 8.0)),
                float(cal.get("floor_height_m", 6.0)),
            )
            return True
        except Exception:
            return False
