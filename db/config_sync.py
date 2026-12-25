"""Synchronization of `vision/config.json` and placeholder entities into `config.*` (APP-04).

Responsibility:
    Keeps PostgreSQL FK prerequisite tables (`config.floor_zone_info`,
    `config.cameras`, `config.tables`, and `config.staff_info`) aligned with
    `vision/config.json` and live CV stream IDs so `silver.*` writes never abort
    with `ForeignKeyViolation`.

External Contracts:
    - Never stores plaintext camera usernames or passwords from `vision/config.json`
      inside PostgreSQL (`SRS NFR-S3` / `config_schema.sql` security policy).
    - Retired tables removed from `vision/config.json` are soft-disabled
      (`is_active = FALSE`) rather than deleted because `silver.*` references
      `config.tables` with `ON DELETE RESTRICT`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from psycopg.types.json import Jsonb

# Valid `config.floor_zone_info.zone_type` enum values enforced by CHECK constraint.
_VALID_ZONE_TYPES = ("dining", "kitchen", "entrance", "break", "service")


def _infer_zone_type(zone_name: str) -> str:
    """Map a human-readable zone name to a valid `config.floor_zone_info.zone_type`."""
    low = zone_name.strip().lower()
    if "kitchen" in low:
        return "kitchen"
    if "entrance" in low or "entry" in low or "door" in low:
        return "entrance"
    if "break" in low or "staff room" in low:
        return "break"
    if "service" in low or "counter" in low or "bar" in low:
        return "service"
    return "dining"


def _is_point_2d(pt: Any) -> bool:
    """Return True if `pt` is a 2-element list/tuple of numeric (non-bool) coordinates."""
    return (
        isinstance(pt, (list, tuple))
        and len(pt) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt)
    )


def _is_rect_4(rect: Any) -> bool:
    """Return True if `rect` is a 4-element list/tuple of numeric (non-bool) values."""
    return (
        isinstance(rect, (list, tuple))
        and len(rect) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rect)
    )


def _derive_camera_region(table_cfg: Mapping[str, Any]) -> list[float]:
    """Derive a valid `[x, y, w, h]` `config.tables.camera_region` box.

    Current UI-saved `vision/config.json` tables store 4-corner `camera_points`
    rather than legacy `region`, whereas `config.tables.camera_region` is
    `NOT NULL` with `jsonb_array_length = 4`. Deriving the axis-aligned bounding
    box keeps the authoritative DDL untouched while staying compatible with both
    legacy and UI-configured tables.
    """
    region = table_cfg.get("region")
    if _is_rect_4(region):
        return [round(float(v), 2) for v in region]  # type: ignore[union-attr]

    pts = table_cfg.get("camera_points")
    if isinstance(pts, list) and len(pts) >= 3 and all(_is_point_2d(p) for p in pts):
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        return [
            round(min_x, 2),
            round(min_y, 2),
            round(max(1.0, max_x - min_x), 2),
            round(max(1.0, max_y - min_y), 2),
        ]

    # Last-resort non-degenerate placeholder box satisfying JSONB array-length CHECK.
    return [0.0, 0.0, 1.0, 1.0]


def _make_initials(name: str) -> str:
    """Return 1-4 uppercase initials satisfying `chk_config_staff_initials`."""
    parts = [p for p in name.strip().replace("_", " ").replace("-", " ").split() if p]
    if len(parts) >= 2:
        raw = "".join(p[0] for p in parts[:4]).upper()
        return raw[:4]
    cleaned = name.strip().upper()
    return (cleaned[:2] or "ST")[:4]


def _clean_positive_float(raw: Any, default: float, upper: float | None = None) -> float:
    """Normalize a positive float, optionally clamping to `upper` for CHECK constraints."""
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if val <= 0.0:
        return default
    if upper is not None and val > upper:
        return upper
    return val


def _clean_port(raw: Any) -> int | None:
    """Validate TCP port inside `[1, 65535]`, else return None."""
    if isinstance(raw, bool):
        return None
    try:
        port = int(raw)
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def _clean_seats(raw: Any, default: int = 4) -> int:
    """Validate table seat count `>= 1`."""
    if isinstance(raw, bool):
        return default
    try:
        seats = int(raw)
    except (TypeError, ValueError):
        return default
    return seats if seats >= 1 else default


def _jsonb_or_none(value: Any) -> Jsonb | None:
    """Wrap a non-None Python value for PostgreSQL `JSONB`, preserving SQL `NULL`."""
    return Jsonb(value) if value is not None else None


def sync_vision_config(conn: Any, config_path: str | Path) -> dict[str, int]:
    """Upsert zones, cameras, and tables from `vision/config.json` into `config.*`.

    Intentionally ignores `username` and `password` keys so RTSP credentials
    never land in PostgreSQL. Tables removed from a zone in `vision/config.json`
    are soft-disabled (`is_active = FALSE`) to preserve Silver historical FKs.

    Returns:
        Summary counts dict: `floor_zones`, `cameras`, `tables_upserted`,
        and `tables_deactivated`.
    """
    counts = {
        "floor_zones": 0,
        "cameras": 0,
        "tables_upserted": 0,
        "tables_deactivated": 0,
    }
    path = Path(config_path)
    if not path.is_file():
        return counts

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return counts

    zones = data.get("zones")
    if not isinstance(zones, list) or not zones:
        return counts

    default_target_fps = _clean_positive_float(data.get("target_fps"), default=5.0, upper=30.0)
    top_calibration = data.get("calibration") if isinstance(data.get("calibration"), dict) else {}

    with conn.cursor() as cur:
        for zone in zones:
            if not isinstance(zone, dict):
                continue
            raw_zone_id = zone.get("zone_id")
            if raw_zone_id is None or isinstance(raw_zone_id, bool):
                continue
            zone_id = str(raw_zone_id).strip()
            if not zone_id:
                continue

            zone_name = str(zone.get("zone_name") or f"Zone {zone_id}").strip() or f"Zone {zone_id}"
            zone_type = _infer_zone_type(zone_name)
            if zone_type not in _VALID_ZONE_TYPES:
                zone_type = "dining"

            # 1. Logical floor zone (`config.floor_zone_info`)
            cur.execute(
                """
                INSERT INTO config.floor_zone_info (
                    floor_zone_id, floor_zone_name, zone_type, is_active
                )
                VALUES (%s, %s, %s, TRUE)
                ON CONFLICT (floor_zone_id) DO UPDATE
                    SET floor_zone_name = EXCLUDED.floor_zone_name,
                        zone_type = EXCLUDED.zone_type,
                        is_active = TRUE,
                        updated_at = now()
                """,
                (zone_id, zone_name, zone_type),
            )
            counts["floor_zones"] += 1

            # 2. Physical camera feed (`config.cameras`) — credentials excluded intentionally.
            cal = zone.get("calibration") if isinstance(zone.get("calibration"), dict) else top_calibration
            cal_pts_raw = cal.get("camera_points") if isinstance(cal, dict) else None
            cal_pts = (
                [[float(p[0]), float(p[1])] for p in cal_pts_raw]
                if isinstance(cal_pts_raw, list)
                and len(cal_pts_raw) >= 4
                and all(_is_point_2d(p) for p in cal_pts_raw)
                else None
            )
            floor_w_m = _clean_positive_float(cal.get("floor_width_m") if isinstance(cal, dict) else None, 8.0)
            floor_h_m = _clean_positive_float(cal.get("floor_height_m") if isinstance(cal, dict) else None, 6.0)
            frame_region_raw = zone.get("frame_region")
            frame_region = (
                [float(v) for v in frame_region_raw] if _is_rect_4(frame_region_raw) else None
            )
            camera_ip = str(zone["camera_ip"]).strip() if zone.get("camera_ip") else None
            stream_path = str(zone["stream"]).strip() if zone.get("stream") else None
            input_type = str(zone.get("input_type") or "RTSP Camera Stream").strip() or "RTSP Camera Stream"
            target_fps = _clean_positive_float(zone.get("target_fps"), default=default_target_fps, upper=30.0)

            cur.execute(
                """
                INSERT INTO config.cameras (
                    camera_zone_id, camera_name, input_type, camera_ip, camera_port,
                    stream_path, frame_region, target_fps, floor_width_m, floor_height_m,
                    calibration_points, is_active
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                ON CONFLICT (camera_zone_id) DO UPDATE
                    SET camera_name = EXCLUDED.camera_name,
                        input_type = EXCLUDED.input_type,
                        camera_ip = EXCLUDED.camera_ip,
                        camera_port = EXCLUDED.camera_port,
                        stream_path = EXCLUDED.stream_path,
                        frame_region = EXCLUDED.frame_region,
                        target_fps = EXCLUDED.target_fps,
                        floor_width_m = EXCLUDED.floor_width_m,
                        floor_height_m = EXCLUDED.floor_height_m,
                        calibration_points = EXCLUDED.calibration_points,
                        is_active = TRUE,
                        updated_at = now()
                """,
                (
                    zone_id,
                    zone_name,
                    input_type,
                    camera_ip,
                    _clean_port(zone.get("camera_port")),
                    stream_path,
                    _jsonb_or_none(frame_region),
                    target_fps,
                    floor_w_m,
                    floor_h_m,
                    _jsonb_or_none(cal_pts),
                ),
            )
            counts["cameras"] += 1

            # 3. Tables belonging to this camera zone (`config.tables`).
            active_table_ids: list[str] = []
            raw_tables = zone.get("tables")
            if isinstance(raw_tables, list):
                for tbl in raw_tables:
                    if not isinstance(tbl, dict):
                        continue
                    raw_tid = tbl.get("table_id")
                    if raw_tid is None or isinstance(raw_tid, bool):
                        continue
                    table_id = str(raw_tid).strip()
                    if not table_id:
                        continue
                    active_table_ids.append(table_id)

                    label = str(tbl.get("label") or f"Table {table_id}").strip() or f"Table {table_id}"
                    seats = _clean_seats(tbl.get("seats"), default=4)
                    cam_region = _derive_camera_region(tbl)

                    cam_pts_raw = tbl.get("camera_points")
                    cam_poly = (
                        [[float(p[0]), float(p[1])] for p in cam_pts_raw]
                        if isinstance(cam_pts_raw, list)
                        and len(cam_pts_raw) >= 3
                        and all(_is_point_2d(p) for p in cam_pts_raw)
                        else None
                    )
                    norm_poly_raw = tbl.get("norm_polygon")
                    norm_poly = (
                        [[float(p[0]), float(p[1])] for p in norm_poly_raw]
                        if isinstance(norm_poly_raw, list)
                        and len(norm_poly_raw) >= 3
                        and all(_is_point_2d(p) for p in norm_poly_raw)
                        else None
                    )
                    norm_pos_raw = tbl.get("norm_pos")
                    norm_center = (
                        [float(norm_pos_raw[0]), float(norm_pos_raw[1])]
                        if _is_point_2d(norm_pos_raw)
                        else None
                    )

                    cur.execute(
                        """
                        INSERT INTO config.tables (
                            table_id, camera_zone_id, floor_zone_id, label, seats,
                            camera_region, camera_polygon, floor_polygon_norm,
                            floor_center_norm, is_active
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE)
                        ON CONFLICT (table_id) DO UPDATE
                            SET camera_zone_id = EXCLUDED.camera_zone_id,
                                floor_zone_id = EXCLUDED.floor_zone_id,
                                label = EXCLUDED.label,
                                seats = EXCLUDED.seats,
                                camera_region = EXCLUDED.camera_region,
                                camera_polygon = EXCLUDED.camera_polygon,
                                floor_polygon_norm = EXCLUDED.floor_polygon_norm,
                                floor_center_norm = EXCLUDED.floor_center_norm,
                                is_active = TRUE,
                                updated_at = now()
                        """,
                        (
                            table_id,
                            zone_id,
                            zone_id,
                            label,
                            seats,
                            Jsonb(cam_region),
                            _jsonb_or_none(cam_poly),
                            _jsonb_or_none(norm_poly),
                            _jsonb_or_none(norm_center),
                        ),
                    )
                    counts["tables_upserted"] += 1

            # Soft-disable tables removed from config.json rather than deleting (protects Silver FKs).
            if active_table_ids:
                cur.execute(
                    """
                    UPDATE config.tables
                       SET is_active = FALSE,
                           updated_at = now()
                     WHERE camera_zone_id = %s
                       AND is_active = TRUE
                       AND NOT (table_id = ANY(%s))
                    """,
                    (zone_id, active_table_ids),
                )
            else:
                cur.execute(
                    """
                    UPDATE config.tables
                       SET is_active = FALSE,
                           updated_at = now()
                     WHERE camera_zone_id = %s
                       AND is_active = TRUE
                    """,
                    (zone_id,),
                )
            counts["tables_deactivated"] += max(0, cur.rowcount or 0)

    conn.commit()
    return counts


def ensure_camera_and_zone(cur: Any, zone_id: str, zone_name: str | None = None) -> None:
    """Ensure placeholder `config.floor_zone_info` and `config.cameras` rows exist.

    Uses `ON CONFLICT DO NOTHING` so existing calibrated metadata from
    `sync_vision_config()` is never overwritten by hot-path fallback calls.
    """
    zid = str(zone_id).strip()
    if not zid:
        raise ValueError("zone_id cannot be empty")
    label = (zone_name or f"Zone {zid}").strip() or f"Zone {zid}"
    zone_type = _infer_zone_type(label)

    cur.execute(
        """
        INSERT INTO config.floor_zone_info (floor_zone_id, floor_zone_name, zone_type, is_active)
        VALUES (%s, %s, %s, TRUE)
        ON CONFLICT (floor_zone_id) DO NOTHING
        """,
        (zid, label, zone_type),
    )
    cur.execute(
        """
        INSERT INTO config.cameras (camera_zone_id, camera_name, is_active)
        VALUES (%s, %s, TRUE)
        ON CONFLICT (camera_zone_id) DO NOTHING
        """,
        (zid, label),
    )


def ensure_table(
    cur: Any,
    table_id: str,
    zone_id: str,
    label: str | None = None,
    seats: int = 4,
) -> None:
    """Ensure a placeholder `config.tables` row exists without overwriting UI geometry."""
    tid = str(table_id).strip()
    zid = str(zone_id).strip()
    if not tid:
        raise ValueError("table_id cannot be empty")
    ensure_camera_and_zone(cur, zid)
    tbl_label = (label or f"Table {tid}").strip() or f"Table {tid}"
    cur.execute(
        """
        INSERT INTO config.tables (
            table_id, camera_zone_id, floor_zone_id, label, seats, camera_region, is_active
        )
        VALUES (%s, %s, %s, %s, %s, %s, TRUE)
        ON CONFLICT (table_id) DO NOTHING
        """,
        (tid, zid, zid, tbl_label, _clean_seats(seats, default=4), Jsonb([0.0, 0.0, 1.0, 1.0])),
    )


def ensure_staff(cur: Any, staff_id: str, name: str | None = None) -> None:
    """Auto-upsert a minimal placeholder `config.staff_info` row for unregistered IDs.

    Semester 1 decision: keeps live CV events from failing with
    `ForeignKeyViolation` when a newly detected staff badge has not yet been
    registered in `StaffPage`. Existing human-edited profiles remain untouched
    thanks to `ON CONFLICT (staff_id) DO NOTHING`.
    """
    sid = str(staff_id).strip()
    if not sid:
        raise ValueError("staff_id cannot be empty")
    display_name = (name or sid).strip() or sid
    initials = _make_initials(display_name)
    cur.execute(
        """
        INSERT INTO config.staff_info (staff_id, name, initials, role, is_active)
        VALUES (%s, %s, %s, 'Waiter', TRUE)
        ON CONFLICT (staff_id) DO NOTHING
        """,
        (sid, display_name, initials),
    )
