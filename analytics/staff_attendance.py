"""KPI #5: Staff Attendance, Shift Hours & Zone Presence Timeline (APP-03 #5)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from analytics.models import (
    AnalyticsEvent,
    AnalyticsEventType,
    CameraGap,
    MappedScene,
    StaffAttendanceRecord,
)


@dataclass(frozen=True)
class StaffAttendanceConfig:
    """Configurable thresholds for KPI #5."""

    on_floor_timeout_sec: float = 30.0     # Staff marked off-floor if unseen > 30 s while camera online
    off_shift_pause_sec: float = 300.0     # Gaps > 5 min pause total_worked_sec accumulation
    checkpoint_interval_sec: float = 60.0  # Periodic Silver heartbeat for open shift updates
    use_utc: bool = False                  # Local timezone by default for work_date & Gantt hours


@dataclass
class ZoneInterval:
    """Continuous presence interval of one waiter inside a named zone."""

    staff_id: str
    zone_id: str
    zone_name: str
    started_at: float
    ended_at: float


def _ts_to_datetime(ts: float, use_utc: bool) -> datetime:
    if use_utc:
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    return datetime.fromtimestamp(ts)


class StaffAttendanceProcessor:
    """Tracks per-day staff attendance, shift hours, on_floor status, and zone Gantt segments (KPI #5)."""

    def __init__(self, config: StaffAttendanceConfig | None = None) -> None:
        self.config = config or StaffAttendanceConfig()
        # (staff_id, work_date) -> StaffAttendanceRecord
        self._records: dict[tuple[str, str], StaffAttendanceRecord] = {}
        self._latest_date_by_staff: dict[str, str] = {}
        self._last_emit_ts: dict[str, float] = {}
        self._last_zone_id: dict[str, str] = {}
        self._zone_intervals: dict[str, list[ZoneInterval]] = {}
        self._zone_last_ts: dict[str, float] = {}

    def process_scene(
        self,
        scene: MappedScene,
        camera_gaps: Iterable[CameraGap] = (),
    ) -> list[AnalyticsEvent]:
        ts = float(scene.timestamp)
        zone_id = scene.zone_id
        if zone_id in self._zone_last_ts and ts < self._zone_last_ts[zone_id]:
            return []
        self._zone_last_ts[zone_id] = ts

        # Outages never count as worked time nor flip staff off-floor falsely
        gap_map = {g.zone_id: g for g in camera_gaps}
        dt_obj = _ts_to_datetime(ts, self.config.use_utc)
        work_date = dt_obj.strftime("%Y-%m-%d")

        events: list[AnalyticsEvent] = []
        seen_ids: set[str] = set()

        for ms in scene.staff:
            sid = ms.staff_id
            seen_ids.add(sid)
            key = (sid, work_date)
            rec = self._records.get(key)
            changed = False

            if rec is None:
                rec = StaffAttendanceRecord(
                    staff_id=sid,
                    work_date=work_date,
                    first_seen_at=ts,
                    last_seen_at=ts,
                    on_floor=True,
                    total_worked_sec=0.0,
                    current_zone=scene.zone_name,
                )
                self._records[key] = rec
                self._latest_date_by_staff[sid] = work_date
                self._last_zone_id[sid] = zone_id
                self._last_emit_ts[sid] = ts
                self._append_zone_interval(sid, zone_id, scene.zone_name, ts)
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.STAFF_ATTENDANCE_UPDATED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(rec).to_dict(),
                    )
                )
                continue

            gap = gap_map.get(zone_id)
            delta = max(0.0, ts - rec.last_seen_at)
            # Subtract any overlapping camera outage before adding to worked time
            if gap is not None:
                delta = max(0.0, delta - gap.duration_sec)
            if 0.0 < delta <= self.config.off_shift_pause_sec:
                rec.total_worked_sec += delta

            if not rec.on_floor or rec.current_zone != scene.zone_name:
                changed = True

            rec.on_floor = True
            rec.current_zone = scene.zone_name
            rec.last_seen_at = ts
            self._latest_date_by_staff[sid] = work_date
            self._last_zone_id[sid] = zone_id
            self._append_zone_interval(sid, zone_id, scene.zone_name, ts)

            if changed or (ts - self._last_emit_ts.get(sid, 0.0)) >= self.config.checkpoint_interval_sec:
                self._last_emit_ts[sid] = ts
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.STAFF_ATTENDANCE_UPDATED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(rec).to_dict(),
                    )
                )

        # Flip staff to off-floor if unseen past timeout while their zone camera is online (and no gap)
        if zone_id not in gap_map:
            for sid, last_z in list(self._last_zone_id.items()):
                if sid in seen_ids or last_z != zone_id:
                    continue
                d_key = self._latest_date_by_staff.get(sid)
                if d_key is None:
                    continue
                rec = self._records.get((sid, d_key))
                if rec is not None and rec.on_floor and (ts - rec.last_seen_at) > self.config.on_floor_timeout_sec:
                    rec.on_floor = False
                    self._last_emit_ts[sid] = ts
                    events.append(
                        AnalyticsEvent(
                            event_type=AnalyticsEventType.STAFF_ATTENDANCE_UPDATED,
                            timestamp=ts,
                            zone_id=zone_id,
                            payload=copy.copy(rec).to_dict(),
                        )
                    )

        return events

    def _append_zone_interval(self, staff_id: str, zone_id: str, zone_name: str, ts: float) -> None:
        intervals = self._zone_intervals.setdefault(staff_id, [])
        if (
            intervals
            and intervals[-1].zone_id == zone_id
            and (ts - intervals[-1].ended_at) <= self.config.on_floor_timeout_sec
        ):
            intervals[-1].ended_at = ts
            intervals[-1].zone_name = zone_name
        else:
            intervals.append(
                ZoneInterval(
                    staff_id=staff_id,
                    zone_id=zone_id,
                    zone_name=zone_name,
                    started_at=ts,
                    ended_at=ts,
                )
            )

    def get_record(self, staff_id: str, work_date: str | None = None) -> StaffAttendanceRecord | None:
        d = work_date or self._latest_date_by_staff.get(staff_id)
        if d is None:
            return None
        return self._records.get((staff_id, d))

    def get_all_latest_records(self) -> list[StaffAttendanceRecord]:
        out: list[StaffAttendanceRecord] = []
        for sid in sorted(self._latest_date_by_staff.keys()):
            rec = self.get_record(sid)
            if rec is not None:
                out.append(rec)
        return out

    def get_staff_on_floor_count(self) -> int:
        return sum(1 for r in self.get_all_latest_records() if r.on_floor)

    def get_zone_intervals(self, staff_id: str) -> list[ZoneInterval]:
        return list(self._zone_intervals.get(staff_id, []))
