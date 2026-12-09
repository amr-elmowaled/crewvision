"""3D-projected 15 FPS Scene stream generator for testing 2D Homography mapping."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import sys
import time
from pathlib import Path

import numpy as np

try:
    from vision.vision_objects import Scene, VPerson, VStaff, VTable
except ImportError:
    _VISION_DIR = str(Path(__file__).resolve().parent)
    if _VISION_DIR not in sys.path:
        sys.path.insert(0, _VISION_DIR)
    from vision_objects import Scene, VPerson, VStaff, VTable


@dataclass
class Entity3D:
    """3D floor-space entity (meters) projected into 2D camera bounding boxes."""

    entity_id: str
    label: str
    x_m: float
    y_m: float
    w_m: float
    d_m: float
    h_m: float
    track_id: int
    occupants: list[int] = field(default_factory=list)


class CameraProjection3D:
    """Pinhole 3D-to-2D CCTV camera model looking down at an 8m x 6m floor."""

    def __init__(self, width: int = 800, height: int = 450) -> None:
        self.width = width
        self.height = height
        self.floor_w_m = 8.0
        self.floor_d_m = 6.0

        # Intrinsics
        fx = fy = 560.0
        cx, cy = width / 2.0, height / 2.0
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Elevated CCTV camera at (4.0m, -4.2m, 3.8m) looking toward (4.0m, 2.8m, 0.2m)
        cam_pos = np.array([4.0, -4.2, 3.8], dtype=np.float64)
        target = np.array([4.0, 2.8, 0.2], dtype=np.float64)
        forward = target - cam_pos
        forward /= np.linalg.norm(forward)

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)  # image +Y points downward

        R = np.vstack([right, down, forward])  # 3x3
        t = (-R @ cam_pos).reshape(3, 1)
        self.P = self.K @ np.hstack([R, t])  # 3x4 projection matrix

        # Exact floor-plane (Z=0) homography and its inverse
        self.H_floor_to_cam = self.P[:, [0, 1, 3]]
        self.H_cam_to_floor = np.linalg.inv(self.H_floor_to_cam)

    def project_point(self, x_m: float, y_m: float, z_m: float = 0.0) -> tuple[float, float]:
        """Project a 3D world point (meters) to 2D camera pixel (u, v)."""
        vec = self.P @ np.array([x_m, y_m, z_m, 1.0], dtype=np.float64)
        w = vec[2] if abs(vec[2]) > 1e-6 else 1e-6
        return float(vec[0] / w), float(vec[1] / w)

    def unproject_floor_pixel(self, u: float, v: float) -> tuple[float, float]:
        """Map a 2D camera pixel (u, v) back onto the Z=0 floor plane in meters."""
        vec = self.H_cam_to_floor @ np.array([u, v, 1.0], dtype=np.float64)
        w = vec[2] if abs(vec[2]) > 1e-6 else 1e-6
        return float(vec[0] / w), float(vec[1] / w)

    def project_box_3d(self, entity: Entity3D) -> tuple[list[tuple[float, float]], tuple[float, float, float, float]]:
        """Return 8 projected 3D corners and the enclosing 2D [x, y, w, h] bounding box."""
        hx, hy = entity.w_m / 2.0, entity.d_m / 2.0
        corners_3d = [
            (entity.x_m - hx, entity.y_m - hy, 0.0),
            (entity.x_m + hx, entity.y_m - hy, 0.0),
            (entity.x_m + hx, entity.y_m + hy, 0.0),
            (entity.x_m - hx, entity.y_m + hy, 0.0),
            (entity.x_m - hx, entity.y_m - hy, entity.h_m),
            (entity.x_m + hx, entity.y_m - hy, entity.h_m),
            (entity.x_m + hx, entity.y_m + hy, entity.h_m),
            (entity.x_m - hx, entity.y_m + hy, entity.h_m),
        ]
        pts = [self.project_point(cx, cy, cz) for cx, cy, cz in corners_3d]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        return pts, (min_x, min_y, max_x - min_x, max_y - min_y)


class SimpleStreamGenerator:
    """15 FPS 3D-projected Scene generator matching the VisionEngine contract."""

    FRAME_WIDTH = 800
    FRAME_HEIGHT = 450

    def __init__(self, zone_id: int = 51, fps: int = 15, buffer_limit: int = 500) -> None:
        self.zone_id = zone_id
        self.fps = max(1, fps)
        self.buffer_limit = buffer_limit
        self.camera = CameraProjection3D(self.FRAME_WIDTH, self.FRAME_HEIGHT)

        self._paused = False
        self._scenario = "crossing"  # "crossing" | "turn_back" | "manual"
        self._elapsed = 0.0
        self._frame_count = 0
        self._cycle_duration = 10.0

        self.tables: list[Entity3D] = []
        self.customers: list[Entity3D] = []
        self.staff: list[Entity3D] = []
        self._latest_scene: Scene | None = None
        self.reset_scene()

    def reset_scene(self) -> None:
        """Reset 3D floor entities: Right Table (2 persons), Left Table (1 person), 2 walking staff."""
        self._elapsed = 0.0
        self._frame_count = 0

        # 3D floor coordinates in meters on an 8m x 6m floor
        # Right Table (Table 01): closer/right, 2 customers; Left Table (Table 02): slightly deeper/left, 1 customer
        self.tables = [
            Entity3D("T1", "Table 01 (Right)", 5.8, 2.7, 1.35, 0.90, 0.76, 1, occupants=[101, 102]),
            Entity3D("T2", "Table 02 (Left)", 2.2, 3.3, 1.35, 0.90, 0.76, 2, occupants=[103]),
        ]

        self.customers = [
            Entity3D("C101", "Customer 101", 5.45, 3.25, 0.45, 0.45, 1.32, 101),
            Entity3D("C102", "Customer 102", 6.15, 3.25, 0.45, 0.45, 1.32, 102),
            Entity3D("C103", "Customer 103", 2.20, 3.85, 0.45, 0.45, 1.32, 103),
        ]

        # 2 Staff walking in 3D floor space (depth Y varies too so box size visibly changes!)
        self.staff = [
            Entity3D("ST-001", "Staff 1 (Right)", 7.1, 1.7, 0.52, 0.45, 1.72, 1),
            Entity3D("ST-002", "Staff 2 (Left)", 0.9, 3.6, 0.52, 0.45, 1.72, 2),
        ]
        self._latest_scene = self._build_scene(time.time())

    def set_scenario(self, scenario: str) -> None:
        if scenario in ("crossing", "turn_back", "manual"):
            self._scenario = scenario
            if scenario != "manual":
                self._elapsed = 0.0

    def scenario(self) -> str:
        return self._scenario

    def pause_streaming(self) -> None:
        self._paused = True

    def resume_streaming(self) -> None:
        self._paused = False

    def is_paused(self) -> bool:
        return self._paused

    def get_buffer_capacity(self) -> int:
        return self.buffer_limit

    def frame_count(self) -> int:
        return self._frame_count

    def latest_scene(self) -> Scene | None:
        return self._latest_scene

    def step(self, dt: float | None = None) -> Scene:
        """Advance 3D simulation by ``dt`` seconds and emit projected 2D Scene."""
        step_dt = dt if dt is not None else (1.0 / self.fps)
        if not self._paused:
            self._frame_count += 1
            if self._scenario != "manual":
                self._elapsed = (self._elapsed + step_dt) % self._cycle_duration
                self._update_staff_positions()
        self._latest_scene = self._build_scene(time.time())
        return self._latest_scene

    def _update_staff_positions(self) -> None:
        """Animate staff in 3D floor meters (X and Y depth) for Crossing / Turn-Back tests."""
        t = self._elapsed
        s1_start = (7.1, 1.7)
        s2_start = (0.9, 3.6)
        mid = (4.0, 2.65)  # Occlusion meeting point in 3D floor center
        s1_cross_end = (0.9, 3.6)
        s2_cross_end = (7.1, 1.7)

        if t < 4.0:
            a = t / 4.0
            p1 = (s1_start[0] + (mid[0] - s1_start[0]) * a, s1_start[1] + (mid[1] - s1_start[1]) * a)
            p2 = (s2_start[0] + (mid[0] - s2_start[0]) * a, s2_start[1] + (mid[1] - s2_start[1]) * a)
        elif t < 5.5:
            p1 = mid
            p2 = mid
        else:
            b = min(1.0, (t - 5.5) / 4.0)
            if self._scenario == "crossing":
                p1 = (mid[0] + (s1_cross_end[0] - mid[0]) * b, mid[1] + (s1_cross_end[1] - mid[1]) * b)
                p2 = (mid[0] + (s2_cross_end[0] - mid[0]) * b, mid[1] + (s2_cross_end[1] - mid[1]) * b)
            else:  # turn_back
                p1 = (mid[0] + (s1_start[0] - mid[0]) * b, mid[1] + (s1_start[1] - mid[1]) * b)
                p2 = (mid[0] + (s2_start[0] - mid[0]) * b, mid[1] + (s2_start[1] - mid[1]) * b)

        self.staff[0].x_m, self.staff[0].y_m = p1
        self.staff[1].x_m, self.staff[1].y_m = p2

    def _build_scene(self, timestamp: float) -> Scene:
        detected: list[object] = []
        for tbl in self.tables:
            _, (bx, by, bw, bh) = self.camera.project_box_3d(tbl)
            detected.append(
                VTable(
                    coordinates=[int(round(bx)), int(round(by))],
                    dimensions=[int(round(bw)), int(round(bh))],
                    table_id=tbl.track_id,
                    occupants=list(tbl.occupants),
                )
            )
        for cust in self.customers:
            _, (bx, by, bw, bh) = self.camera.project_box_3d(cust)
            detected.append(
                VPerson(
                    coordinates=[int(round(bx)), int(round(by))],
                    dimensions=[int(round(bw)), int(round(bh))],
                    track_id=cust.track_id,
                )
            )
        for st in self.staff:
            _, (bx, by, bw, bh) = self.camera.project_box_3d(st)
            detected.append(
                VStaff(
                    coordinates=[int(round(bx)), int(round(by))],
                    dimensions=[int(round(bw)), int(round(bh))],
                    track_id=st.track_id,
                    staff_id=st.entity_id,
                )
            )
        return Scene(zone_id=self.zone_id, timestamp=timestamp, detected_objects=detected)

    async def create_stream(self):
        """Async generator yielding 15 Scene objects per second (VisionEngine contract)."""
        interval = 1.0 / self.fps
        while True:
            if self._paused:
                await asyncio.sleep(0.1)
                continue
            yield self.step(interval)
            await asyncio.sleep(interval)
