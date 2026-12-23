"""Shared domain models, Silver-layer events, and helpers for CrewVision Analytics (APP-03)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import re
from typing import Any

from vision.vision_objects import VPerson, VStaff


def is_staff_person(person: VPerson) -> bool:
    """Semester 1 simple boolean staff classifier (compatible with both main & OSNet branches)."""
    if isinstance(person, VStaff):
        return True
    identity_getter = getattr(person, "get_identity_state", None)
    if callable(identity_getter) and identity_getter() == "staff":
        return True
    return False


def get_staff_id(person: VPerson) -> str | None:
    """Return permanent staff_id for a staff observation, or None for customers."""
    if isinstance(person, VStaff):
        sid = person.get_staff_id()
        return str(sid).strip() if sid is not None and str(sid).strip() else None
    getter = getattr(person, "get_staff_id", None)
    if callable(getter):
        sid = getter()
        return str(sid).strip() if sid is not None and str(sid).strip() else None
    return None


def normalize_id(raw_id: object, field_name: str = "id") -> str:
    """Normalize numeric or string IDs to a non-empty canonical string (rejects bool/None)."""
    if raw_id is None or isinstance(raw_id, bool):
        raise ValueError(f"{field_name} cannot be None or bool")
    text = str(raw_id).strip()
    if not text:
        raise ValueError(f"{field_name} cannot be empty")
    return text


def safe_ui_table_id(raw_id: object, fallback: int) -> int:
    """Extract a deterministic positive integer ID for PyQt6 UI widgets."""
    if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
        return raw_id
    if isinstance(raw_id, str):
        text = raw_id.strip()
        if text.isdigit() and int(text) > 0:
            return int(text)
        m = re.search(r"(\d+)$", text)
        if m and int(m.group(1)) > 0:
            return int(m.group(1))
    return fallback


def is_valid_track_id(tid: object) -> bool:
    return isinstance(tid, int) and not isinstance(tid, bool)


# ---------------------------------------------------------------------------
# Configured Static Floor Geometry & Mapped Live Scene Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfiguredTable:
    """Static 2D floor table configuration loaded from vision/config.json (or DB config.tables)."""

    table_id: str
    zone_id: str
    label: str
    x_m: float
    y_m: float
    norm_x: float
    norm_y: float
    floor_polygon_m: tuple[tuple[float, float], ...] = ()
    norm_polygon: tuple[tuple[float, float], ...] = ()
    seats: int = 4

    def distance_to_point(self, px_m: float, py_m: float) -> float:
        """Return shortest distance in meters from (px_m, py_m) to table footprint (0.0 if inside)."""
        if len(self.floor_polygon_m) >= 3:
            xs = [p[0] for p in self.floor_polygon_m]
            ys = [p[1] for p in self.floor_polygon_m]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            dx = max(0.0, min_x - px_m, px_m - max_x)
            dy = max(0.0, min_y - py_m, py_m - max_y)
            return math.hypot(dx, dy)
        return math.hypot(px_m - self.x_m, py_m - self.y_m)


@dataclass(frozen=True)
class MappedStaff:
    """Single staff observation projected onto the 2D floor plane in meters & [0..1]."""

    staff_id: str
    track_id: int
    zone_id: str
    x_m: float
    y_m: float
    norm_x: float
    norm_y: float


@dataclass(frozen=True)
class MappedCustomer:
    """Single customer observation projected onto the 2D floor plane in meters & [0..1]."""

    track_id: int
    zone_id: str
    x_m: float
    y_m: float
    norm_x: float
    norm_y: float


@dataclass(frozen=True)
class MappedTableSnapshot:
    """Per-frame snapshot of one configured table and the customer track IDs currently at it."""

    table_id: str
    zone_id: str
    label: str
    x_m: float
    y_m: float
    norm_x: float
    norm_y: float
    seats: int = 4
    occupant_track_ids: tuple[int, ...] = ()
    floor_polygon_m: tuple[tuple[float, float], ...] = ()
    norm_polygon: tuple[tuple[float, float], ...] = ()

    @property
    def is_occupied_raw(self) -> bool:
        return len(self.occupant_track_ids) > 0


@dataclass(frozen=True)
class MappedScene:
    """2D-mapped frame ready to be consumed simultaneously by all 6 Analytics KPIs."""

    zone_id: str
    zone_name: str
    timestamp: float
    staff: tuple[MappedStaff, ...] = ()
    customers: tuple[MappedCustomer, ...] = ()
    tables: tuple[MappedTableSnapshot, ...] = ()


# ---------------------------------------------------------------------------
# Silver-Layer Event Enums & Domain Records (DB Contract for APP-04)
# ---------------------------------------------------------------------------


class AnalyticsEventType(str, Enum):
    """Canonical event types emitted by the 6 KPIs for PostgreSQL Silver storage & UI updates."""

    CAMERA_GAP_RECORDED = "camera_gap_recorded"

    SESSION_OPENED = "session_opened"
    SESSION_UPDATED = "session_updated"
    SESSION_CLOSED = "session_closed"

    VISIT_STARTED = "visit_started"
    VISIT_ENDED = "visit_ended"

    STAFF_STATE_STARTED = "staff_state_started"
    STAFF_STATE_ENDED = "staff_state_ended"

    STAFF_DISTANCE_UPDATED = "staff_distance_updated"
    STAFF_DISTANCE_CLOSED = "staff_distance_closed"

    STAFF_ATTENDANCE_UPDATED = "staff_attendance_updated"

    CUSTOMER_COUNT_CHANGED = "customer_count_changed"


@dataclass(frozen=True)
class AnalyticsEvent:
    """Envelope emitted by AnalyticsPipeline into db_queue / Silver Writer."""

    event_type: AnalyticsEventType
    timestamp: float
    zone_id: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "zone_id": self.zone_id,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class CameraGap:
    """Missing-video / disconnect interval excluded from all KPI metrics (SRS NFR-R3)."""

    gap_id: int
    zone_id: str
    gap_start: float
    gap_end: float | None
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TableSession:
    """Confirmed customer dining session (1-to-1 with silver.table_sessions)."""

    session_id: int
    zone_id: str
    table_id: str
    label: str
    occupied_at: float
    freed_at: float | None = None
    outage_sec: float = 0.0
    party_size: int = 1
    first_contact_sec: int | None = None
    closed_during_outage: bool = False

    @property
    def is_open(self) -> bool:
        return self.freed_at is None

    def effective_duration_sec(self, as_of: float | None = None) -> float:
        end_ts = self.freed_at if self.freed_at is not None else as_of
        if end_ts is None:
            return 0.0
        raw_span = max(0.0, float(end_ts) - self.occupied_at)
        return max(0.0, raw_span - self.outage_sec)

    @property
    def duration_sec(self) -> float:
        if self.freed_at is None:
            return 0.0
        return self.effective_duration_sec()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["duration_sec"] = round(self.duration_sec, 2)
        return d


@dataclass
class ServiceVisit:
    """Verified staff visit to a table (1-to-1 with silver.service_visits)."""

    visit_id: int
    zone_id: str
    table_id: str
    table_label: str
    staff_id: str
    started_at: float
    ended_at: float | None = None
    session_id: int | None = None
    service_latency_sec: float | None = None
    is_first_contact: bool = False

    @property
    def is_open(self) -> bool:
        return self.ended_at is None

    def duration_sec(self, as_of: float | None = None) -> float:
        end_ts = self.ended_at if self.ended_at is not None else as_of
        if end_ts is None:
            return 0.0
        return max(0.0, float(end_ts) - self.started_at)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StaffStateEpisode:
    """Continuous active / idle / break episode (1-to-1 with silver.staff_states)."""

    episode_id: int
    staff_id: str
    zone_id: str
    activity_state: str  # "active" | "idle" | "break"
    state_reason: str | None  # None | "stationary" | "off_camera" | "break_zone"
    started_at: float
    last_seen_at: float
    outage_sec: float = 0.0
    is_closed: bool = False

    def effective_duration_sec(self, as_of: float | None = None) -> float:
        end_ts = self.last_seen_at if self.is_closed else (as_of if as_of is not None else self.last_seen_at)
        raw_span = max(0.0, float(end_ts) - self.started_at)
        return max(0.0, raw_span - self.outage_sec)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["duration_sec"] = round(self.effective_duration_sec(), 2)
        return d


@dataclass
class StaffHourlyDistance:
    """Smoothed distance walked by one waiter in one clock hour (silver.staff_distance_walked)."""

    staff_id: str
    hour_bucket_start: float
    distance_m: float = 0.0
    last_seen_at: float = 0.0
    is_closed: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["distance_m"] = round(self.distance_m, 2)
        return d


@dataclass
class StaffAttendanceRecord:
    """Daily attendance summary for one waiter (silver.staff_attendance)."""

    staff_id: str
    work_date: str  # YYYY-MM-DD (UTC or local consistent with processor tz)
    first_seen_at: float
    last_seen_at: float
    on_floor: bool = True
    total_worked_sec: float = 0.0
    current_zone: str = ""

    @property
    def shift_hours(self) -> float:
        return round(self.total_worked_sec / 3600.0, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["shift_hours"] = self.shift_hours
        return d


@dataclass(frozen=True)
class CustomerCountSpan:
    """Run-length encoded customer count span in a floor zone."""

    zone_id: str
    customer_count: int
    started_at: float
    last_seen_at: float
    is_closed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
