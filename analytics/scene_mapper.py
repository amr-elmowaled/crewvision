"""2D Scene Mapper: converts raw pixel Scene streams into meter-calibrated MappedScene frames."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from analytics.models import (
    ConfiguredTable,
    MappedCustomer,
    MappedScene,
    MappedStaff,
    MappedTableSnapshot,
    get_staff_id,
    is_staff_person,
    is_valid_track_id,
    normalize_id,
)
from vision.vision_objects import Scene, VPerson


def _compute_homography_dlt(src_pts: Sequence[Sequence[float]], dst_pts: Sequence[Sequence[float]]) -> np.ndarray:
    """Pure-NumPy 4-point planar homography (Direct Linear Transform) — zero OpenCV dependency."""
    if len(src_pts) < 4 or len(dst_pts) < 4:
        raise ValueError("At least 4 point correspondences are required for homography.")
    rows: list[list[float]] = []
    for (u, v), (x, y) in zip(src_pts[:4], dst_pts[:4]):
        u, v, x, y = float(u), float(v), float(x), float(y)
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, u * x, v * x, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, u * y, v * y, y])
    A = np.asarray(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


class LightweightFloorProjector:
    """Headless 2D Homography projector matching FloorMapper math with bounded track memory."""

    def __init__(
        self,
        floor_width_m: float = 8.0,
        floor_height_m: float = 6.0,
        ema_alpha: float = 0.35,
        track_ttl_sec: float = 60.0,
    ) -> None:
        self.floor_width_m = max(0.5, float(floor_width_m))
        self.floor_height_m = max(0.5, float(floor_height_m))
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.track_ttl_sec = max(5.0, float(track_ttl_sec))
        self.H: np.ndarray | None = None

        self._smoothed_pos: dict[int, tuple[float, float]] = {}
        self._expected_heights: dict[int, float] = {}
        self._last_seen: dict[int, float] = {}

    @property
    def is_calibrated(self) -> bool:
        return self.H is not None

    def calibrate(
        self,
        camera_points: Sequence[Sequence[float]],
        floor_width_m: float,
        floor_height_m: float,
    ) -> np.ndarray:
        self.floor_width_m = max(0.5, float(floor_width_m))
        self.floor_height_m = max(0.5, float(floor_height_m))
        dst = [
            [0.0, self.floor_height_m],
            [self.floor_width_m, self.floor_height_m],
            [self.floor_width_m, 0.0],
            [0.0, 0.0],
        ]
        self.H = _compute_homography_dlt(camera_points, dst)
        self.reset_state()
        return self.H

    def reset_state(self) -> None:
        self._smoothed_pos.clear()
        self._expected_heights.clear()
        self._last_seen.clear()

    def project_to_meters(self, u: float, v: float) -> tuple[float, float]:
        if self.H is None:
            raise RuntimeError("Floor projector is not calibrated.")
        vec = self.H @ np.array([float(u), float(v), 1.0], dtype=np.float64)
        w = vec[2] if abs(vec[2]) > 1e-9 else 1e-9
        return float(vec[0] / w), float(vec[1] / w)

    def project_to_normalized(self, x_m: float, y_m: float, clamp: bool = True) -> tuple[float, float]:
        nx = x_m / self.floor_width_m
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
        timestamp: float | None = None,
        smooth: bool = True,
    ) -> tuple[float, float, float, float]:
        x, y = float(coordinates[0]), float(coordinates[1])
        w, h = float(dimensions[0]), float(dimensions[1])

        if track_id is not None and h > 10.0:
            prev_h = self._expected_heights.get(track_id)
            if prev_h is None:
                self._expected_heights[track_id] = h
            elif h < prev_h * 0.70:
                h = prev_h
            else:
                self._expected_heights[track_id] = 0.85 * prev_h + 0.15 * h

        u, v = x + w * 0.5, y + h
        xm, ym = self.project_to_meters(u, v)

        if smooth and track_id is not None:
            prev = self._smoothed_pos.get(track_id)
            if prev is None:
                self._smoothed_pos[track_id] = (xm, ym)
            else:
                a = self.ema_alpha
                xm = a * xm + (1.0 - a) * prev[0]
                ym = a * ym + (1.0 - a) * prev[1]
                self._smoothed_pos[track_id] = (xm, ym)
            if timestamp is not None:
                self._last_seen[track_id] = timestamp

        nx, ny = self.project_to_normalized(xm, ym, clamp=True)
        return xm, ym, nx, ny

    def prune_stale_tracks(self, now_ts: float) -> None:
        """Keep per-track state O(1) across 12+ hour shifts (SRS NFR-R1)."""
        cutoff = now_ts - self.track_ttl_sec
        stale = [tid for tid, ts in self._last_seen.items() if ts < cutoff]
        for tid in stale:
            self._last_seen.pop(tid, None)
            self._smoothed_pos.pop(tid, None)
            self._expected_heights.pop(tid, None)


@dataclass
class _ZoneCalibration:
    zone_id: str
    zone_name: str
    projector: LightweightFloorProjector | None
    tables: list[ConfiguredTable]


class SceneMapper:
    """Projects raw CV/Simulator Scenes onto 2D floor meters and attaches configured tables."""

    def __init__(
        self,
        seat_distance_m: float = 0.65,
        ema_alpha: float = 0.35,
    ) -> None:
        self.seat_distance_m = max(0.1, float(seat_distance_m))
        self.ema_alpha = ema_alpha
        self._zones: dict[str, _ZoneCalibration] = {}

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path,
        seat_distance_m: float = 0.65,
        ema_alpha: float = 0.35,
    ) -> SceneMapper:
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls.from_config_dict(data, seat_distance_m=seat_distance_m, ema_alpha=ema_alpha)

    @classmethod
    def from_config_dict(
        cls,
        config_data: Mapping[str, object],
        seat_distance_m: float = 0.65,
        ema_alpha: float = 0.35,
    ) -> SceneMapper:
        mapper = cls(seat_distance_m=seat_distance_m, ema_alpha=ema_alpha)
        mapper.reload_config(config_data)
        return mapper

    def reload_config(self, config_data: Mapping[str, object]) -> None:
        """Load or refresh per-zone homography calibration and static 4-point tables."""
        self._zones.clear()
        top_cal = config_data.get("calibration") if isinstance(config_data, Mapping) else None
        raw_zones = config_data.get("zones") if isinstance(config_data, Mapping) else None
        if not isinstance(raw_zones, Sequence):
            return

        for z in raw_zones:
            if not isinstance(z, Mapping):
                continue
            zid = normalize_id(z.get("zone_id", "default"), "zone_id")
            zname = str(z.get("zone_name", f"Zone {zid}"))
            cal = z.get("calibration") or top_cal
            projector: LightweightFloorProjector | None = None
            if isinstance(cal, Mapping) and isinstance(cal.get("camera_points"), Sequence) and len(cal["camera_points"]) >= 4:
                projector = LightweightFloorProjector(
                    floor_width_m=float(cal.get("floor_width_m", 8.0)),
                    floor_height_m=float(cal.get("floor_height_m", 6.0)),
                    ema_alpha=self.ema_alpha,
                )
                projector.calibrate(
                    cal["camera_points"],
                    float(cal.get("floor_width_m", 8.0)),
                    float(cal.get("floor_height_m", 6.0)),
                )

            tables: list[ConfiguredTable] = []
            for idx, raw_t in enumerate(z.get("tables") or [], start=1):
                if not isinstance(raw_t, Mapping):
                    continue
                tid = normalize_id(raw_t.get("table_id", idx), "table_id")
                label = str(raw_t.get("label", f"Table {idx:02d}"))
                seats = max(1, int(raw_t.get("seats", 4)))
                cam_pts = raw_t.get("camera_points")
                raw_poly_m = raw_t.get("floor_polygon_m")
                raw_poly_norm = raw_t.get("norm_polygon")
                raw_floor_m = raw_t.get("floor_m")
                raw_norm_pos = raw_t.get("norm_pos")

                poly_m: tuple[tuple[float, float], ...] = ()
                poly_norm: tuple[tuple[float, float], ...] = ()

                if isinstance(raw_poly_m, Sequence) and len(raw_poly_m) >= 3:
                    poly_m = tuple((float(p[0]), float(p[1])) for p in raw_poly_m)
                elif isinstance(cam_pts, Sequence) and len(cam_pts) == 4 and projector is not None:
                    poly_m = tuple(projector.project_to_meters(float(p[0]), float(p[1])) for p in cam_pts)

                if isinstance(raw_poly_norm, Sequence) and len(raw_poly_norm) >= 3:
                    poly_norm = tuple((float(p[0]), float(p[1])) for p in raw_poly_norm)
                elif poly_m and projector is not None:
                    poly_norm = tuple(projector.project_to_normalized(p[0], p[1], clamp=True) for p in poly_m)

                if isinstance(raw_floor_m, Sequence) and len(raw_floor_m) == 2:
                    xm, ym = float(raw_floor_m[0]), float(raw_floor_m[1])
                elif poly_m:
                    xm = sum(p[0] for p in poly_m) / len(poly_m)
                    ym = sum(p[1] for p in poly_m) / len(poly_m)
                else:
                    continue  # Skip uncalibrated non-2D legacy table entries

                if isinstance(raw_norm_pos, Sequence) and len(raw_norm_pos) == 2:
                    nx, ny = float(raw_norm_pos[0]), float(raw_norm_pos[1])
                elif projector is not None:
                    nx, ny = projector.project_to_normalized(xm, ym, clamp=True)
                else:
                    nx, ny = 0.5, 0.5

                tables.append(
                    ConfiguredTable(
                        table_id=tid,
                        zone_id=zid,
                        label=label,
                        x_m=xm,
                        y_m=ym,
                        norm_x=nx,
                        norm_y=ny,
                        floor_polygon_m=poly_m,
                        norm_polygon=poly_norm,
                        seats=seats,
                    )
                )

            self._zones[zid] = _ZoneCalibration(
                zone_id=zid,
                zone_name=zname,
                projector=projector,
                tables=tables,
            )

    def register_zone(
        self,
        zone_id: str | int,
        zone_name: str,
        tables: Sequence[ConfiguredTable] = (),
        camera_points: Sequence[Sequence[float]] | None = None,
        floor_width_m: float = 8.0,
        floor_height_m: float = 6.0,
    ) -> None:
        """Programmatically register a zone (handy for tests & dynamic UI updates)."""
        zid = normalize_id(zone_id, "zone_id")
        projector: LightweightFloorProjector | None = None
        if camera_points is not None and len(camera_points) >= 4:
            projector = LightweightFloorProjector(floor_width_m, floor_height_m, self.ema_alpha)
            projector.calibrate(camera_points, floor_width_m, floor_height_m)
        self._zones[zid] = _ZoneCalibration(
            zone_id=zid,
            zone_name=zone_name,
            projector=projector,
            tables=list(tables),
        )

    def get_configured_tables(self, zone_id: str | int | None = None) -> list[ConfiguredTable]:
        if zone_id is not None:
            zc = self._zones.get(normalize_id(zone_id, "zone_id"))
            return list(zc.tables) if zc else []
        out: list[ConfiguredTable] = []
        for zc in self._zones.values():
            out.extend(zc.tables)
        return out

    def get_zone_name(self, zone_id: str | int) -> str:
        zid = normalize_id(zone_id, "zone_id")
        zc = self._zones.get(zid)
        return zc.zone_name if zc else f"Zone {zid}"

    def map_scene(self, scene: Scene, smooth: bool = True) -> MappedScene:
        """Convert a raw pixel Scene into a meter-calibrated MappedScene with customer-only table occupancy."""
        zid = normalize_id(scene.get_zone_id(), "zone_id")
        ts = float(scene.get_timestamp())
        zc = self._zones.get(zid)
        zname = zc.zone_name if zc else f"Zone {zid}"
        projector = zc.projector if zc else None

        staff_list: list[MappedStaff] = []
        customer_list: list[MappedCustomer] = []
        staff_track_ids: set[int] = set()

        for person in scene.get_persons():
            tid = person.get_track_id()
            if not is_valid_track_id(tid):
                continue
            coords = person.get_coordinates()
            dims = person.get_dimensions()
            if projector is not None and projector.is_calibrated:
                xm, ym, nx, ny = projector.map_detection(
                    coords, dims, track_id=tid, timestamp=ts, smooth=smooth
                )
            else:
                # Fallback if zone isn't calibrated yet: preserve raw footpoint pixels
                xm = float(coords[0]) + float(dims[0]) * 0.5
                ym = float(coords[1]) + float(dims[1])
                nx, ny = 0.5, 0.5

            if is_staff_person(person):
                sid = get_staff_id(person)
                if sid:
                    staff_track_ids.add(tid)
                    staff_list.append(
                        MappedStaff(
                            staff_id=sid,
                            track_id=tid,
                            zone_id=zid,
                            x_m=xm,
                            y_m=ym,
                            norm_x=nx,
                            norm_y=ny,
                        )
                    )
                    continue
            customer_list.append(
                MappedCustomer(
                    track_id=tid,
                    zone_id=zid,
                    x_m=xm,
                    y_m=ym,
                    norm_x=nx,
                    norm_y=ny,
                )
            )

        if projector is not None:
            projector.prune_stale_tracks(ts)

        table_snapshots: list[MappedTableSnapshot] = []
        configured_tables = zc.tables if zc else []

        if configured_tables:
            # Assign each customer to at most one nearest table within seat_distance_m
            table_occ: dict[str, list[int]] = {t.table_id: [] for t in configured_tables}
            for cust in customer_list:
                best_tid: str | None = None
                best_dist = self.seat_distance_m
                for tbl in configured_tables:
                    d = tbl.distance_to_point(cust.x_m, cust.y_m)
                    if d <= best_dist:
                        best_dist = d
                        best_tid = tbl.table_id
                if best_tid is not None:
                    table_occ[best_tid].append(cust.track_id)

            for tbl in configured_tables:
                table_snapshots.append(
                    MappedTableSnapshot(
                        table_id=tbl.table_id,
                        zone_id=zid,
                        label=tbl.label,
                        x_m=tbl.x_m,
                        y_m=tbl.y_m,
                        norm_x=tbl.norm_x,
                        norm_y=tbl.norm_y,
                        seats=tbl.seats,
                        occupant_track_ids=tuple(sorted(table_occ[tbl.table_id])),
                        floor_polygon_m=tbl.floor_polygon_m,
                        norm_polygon=tbl.norm_polygon,
                    )
                )
        else:
            # Backwards-compatible fallback for Simulator/legacy Scene objects carrying VTable
            for vt in scene.get_tables():
                tid = normalize_id(vt.get_id(), "table_id")
                occ_ids = tuple(
                    sorted(
                        oid
                        for oid in vt.get_occupants()
                        if is_valid_track_id(oid) and oid not in staff_track_ids
                    )
                )
                coords = vt.get_coordinates()
                dims = vt.get_dimensions()
                if projector is not None and projector.is_calibrated:
                    xm, ym = projector.project_to_meters(
                        float(coords[0]) + float(dims[0]) * 0.5,
                        float(coords[1]) + float(dims[1]),
                    )
                    nx, ny = projector.project_to_normalized(xm, ym, clamp=True)
                else:
                    xm = float(coords[0]) + float(dims[0]) * 0.5
                    ym = float(coords[1]) + float(dims[1]) * 0.5
                    nx, ny = 0.5, 0.5
                table_snapshots.append(
                    MappedTableSnapshot(
                        table_id=tid,
                        zone_id=zid,
                        label=f"Table {tid}",
                        x_m=xm,
                        y_m=ym,
                        norm_x=nx,
                        norm_y=ny,
                        occupant_track_ids=occ_ids,
                    )
                )

        return MappedScene(
            zone_id=zid,
            zone_name=zname,
            timestamp=ts,
            staff=tuple(staff_list),
            customers=tuple(customer_list),
            tables=tuple(table_snapshots),
        )
