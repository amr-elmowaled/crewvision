"""KPI #1: Staff Movement Distance & Active/Idle/Break Time (SRS FR-1.1..1.4, FR-2.1..2.5)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Iterable

from analytics.models import (
    AnalyticsEvent,
    AnalyticsEventType,
    CameraGap,
    MappedScene,
    StaffHourlyDistance,
    StaffStateEpisode,
)


@dataclass(frozen=True)
class StaffMovementConfig:
    """Configurable thresholds for KPI #1 (SRS Appendix A.2..A.4 & C)."""

    min_step_m: float = 0.15         # Dead-band anchor threshold suppressing bbox jitter (<= 10 m/h phantom)
    max_speed_mps: float = 4.0       # Reject implausible homography teleport jumps
    v_idle_mps: float = 0.20         # Below this speed continuously -> idle (SRS FR-2.1)
    tau_idle_sec: float = 30.0       # Continuous stillness duration before classifying as idle
    tau_break_sec: float = 300.0     # Continuous off-camera or break-zone duration before break (5 min)
    distance_emit_interval_sec: float = 60.0
    break_zone_names: frozenset[str] = frozenset({"break", "break room", "staff room"})


@dataclass(frozen=True)
class StaffMovementSummary:
    """Per-employee movement & activity summary for UI and daily reports."""

    staff_id: str
    current_state: str  # "active" | "idle" | "break"
    total_distance_m: float
    active_sec: float
    idle_sec: float
    break_count: int
    total_break_sec: float
    longest_break_sec: float


@dataclass
class _StaffMoveState:
    staff_id: str
    zone_id: str
    anchor_x: float
    anchor_y: float
    anchor_ts: float
    last_x: float
    last_y: float
    last_seen_ts: float
    still_since_ts: float | None = None
    in_break_zone_since_ts: float | None = None
    active_episode: StaffStateEpisode | None = None
    current_hour_bucket: StaffHourlyDistance | None = None
    last_distance_emit_ts: float = 0.0


def _floor_hour(ts: float) -> float:
    return math.floor(ts / 3600.0) * 3600.0


class StaffMovementProcessor:
    """Computes jitter-free meters walked per hour/day and active/idle/break episodes (KPI #1)."""

    def __init__(self, config: StaffMovementConfig | None = None) -> None:
        self.config = config or StaffMovementConfig()
        self._staff: dict[str, _StaffMoveState] = {}
        self._closed_episodes: list[StaffStateEpisode] = []
        self._closed_hours: list[StaffHourlyDistance] = []
        self._episode_seq = 0
        self._zone_last_ts: dict[str, float] = {}

    def _next_episode_id(self) -> int:
        self._episode_seq += 1
        return self._episode_seq

    def process_scene(
        self,
        scene: MappedScene,
        camera_gaps: Iterable[CameraGap] = (),
    ) -> list[AnalyticsEvent]:
        """Update distance and activity state for all visible (and absent) staff."""
        ts = float(scene.timestamp)
        zone_id = scene.zone_id
        if zone_id in self._zone_last_ts and ts < self._zone_last_ts[zone_id]:
            return []
        self._zone_last_ts[zone_id] = ts

        events: list[AnalyticsEvent] = []
        gap_list = list(camera_gaps)
        is_break_zone = scene.zone_name.strip().lower() in self.config.break_zone_names

        # Credit any overlapping camera outages onto ongoing episodes in this zone (never split rows!)
        for gap in gap_list:
            for st in self._staff.values():
                if st.zone_id == gap.zone_id and st.active_episode is not None and not st.active_episode.is_closed:
                    st.active_episode.outage_sec += gap.duration_sec
                    # Advance last_seen_ts past outage so absence during outage is NOT counted as a break
                    st.last_seen_ts = ts
                    st.anchor_ts = ts

        seen_staff_ids: set[str] = set()
        hour_start = _floor_hour(ts)

        for ms in scene.staff:
            sid = ms.staff_id
            seen_staff_ids.add(sid)
            st = self._staff.get(sid)

            if st is None:
                ep = StaffStateEpisode(
                    episode_id=self._next_episode_id(),
                    staff_id=sid,
                    zone_id=zone_id,
                    activity_state="active",
                    state_reason=None,
                    started_at=ts,
                    last_seen_at=ts,
                )
                hb = StaffHourlyDistance(staff_id=sid, hour_bucket_start=hour_start, distance_m=0.0, last_seen_at=ts)
                st = _StaffMoveState(
                    staff_id=sid,
                    zone_id=zone_id,
                    anchor_x=ms.x_m,
                    anchor_y=ms.y_m,
                    anchor_ts=ts,
                    last_x=ms.x_m,
                    last_y=ms.y_m,
                    last_seen_ts=ts,
                    active_episode=ep,
                    current_hour_bucket=hb,
                    last_distance_emit_ts=ts,
                )
                self._staff[sid] = st
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.STAFF_STATE_STARTED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(ep).to_dict(),
                    )
                )
                continue

            # Roll over hourly distance bucket if clock hour advanced
            if st.current_hour_bucket is not None and hour_start > st.current_hour_bucket.hour_bucket_start:
                st.current_hour_bucket.is_closed = True
                self._closed_hours.append(st.current_hour_bucket)
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.STAFF_DISTANCE_CLOSED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(st.current_hour_bucket).to_dict(),
                    )
                )
                st.current_hour_bucket = StaffHourlyDistance(
                    staff_id=sid, hour_bucket_start=hour_start, distance_m=0.0, last_seen_at=ts
                )
                st.last_distance_emit_ts = ts

            # Compute anchor-based jitter-suppressed step distance (SRS A.2 / A.3)
            dt_anchor = max(1e-6, ts - st.anchor_ts)
            disp = math.hypot(ms.x_m - st.anchor_x, ms.y_m - st.anchor_y)
            moved_meaningfully = False

            if disp >= self.config.min_step_m:
                speed = disp / dt_anchor
                if speed <= self.config.max_speed_mps:
                    if st.current_hour_bucket is not None:
                        st.current_hour_bucket.distance_m += disp
                        st.current_hour_bucket.last_seen_at = ts
                    moved_meaningfully = speed >= self.config.v_idle_mps
                # Advance anchor even on rejected teleport so we re-sync cleanly
                st.anchor_x, st.anchor_y, st.anchor_ts = ms.x_m, ms.y_m, ts

            if st.current_hour_bucket is not None:
                st.current_hour_bucket.last_seen_at = ts
                if (ts - st.last_distance_emit_ts) >= self.config.distance_emit_interval_sec:
                    st.last_distance_emit_ts = ts
                    events.append(
                        AnalyticsEvent(
                            event_type=AnalyticsEventType.STAFF_DISTANCE_UPDATED,
                            timestamp=ts,
                            zone_id=zone_id,
                            payload=copy.copy(st.current_hour_bucket).to_dict(),
                        )
                    )

            st.zone_id = zone_id
            st.last_x, st.last_y = ms.x_m, ms.y_m
            st.last_seen_ts = ts

            # State machine: break_zone -> break, moving -> active, still >= tau_idle -> idle
            if is_break_zone:
                if st.in_break_zone_since_ts is None:
                    st.in_break_zone_since_ts = ts
                if (ts - st.in_break_zone_since_ts) >= self.config.tau_break_sec:
                    self._transition_state(
                        st, "break", "break_zone", st.in_break_zone_since_ts, ts, zone_id, events
                    )
                    continue
            else:
                st.in_break_zone_since_ts = None

            if moved_meaningfully:
                st.still_since_ts = None
                self._transition_state(st, "active", None, ts, ts, zone_id, events)
            else:
                if st.still_since_ts is None:
                    st.still_since_ts = ts
                # If returning from an off-camera break onto the floor, switch back to active
                if st.active_episode is not None and st.active_episode.activity_state == "break":
                    self._transition_state(st, "active", None, ts, ts, zone_id, events)
                    st.still_since_ts = ts
                elif (ts - st.still_since_ts) >= self.config.tau_idle_sec:
                    self._transition_state(
                        st, "idle", "stationary", st.still_since_ts, ts, zone_id, events
                    )
                elif st.active_episode is not None:
                    st.active_episode.last_seen_at = ts

        # Check off-camera break for staff previously seen in this zone while camera is online
        for sid, st in self._staff.items():
            if sid in seen_staff_ids or st.zone_id != zone_id:
                continue
            absence_sec = ts - st.last_seen_ts
            if absence_sec >= self.config.tau_break_sec:
                self._transition_state(st, "break", "off_camera", st.last_seen_ts, ts, zone_id, events)
            elif st.active_episode is not None and st.active_episode.activity_state == "break":
                st.active_episode.last_seen_at = ts

        return events

    def _transition_state(
        self,
        st: _StaffMoveState,
        new_state: str,
        reason: str | None,
        backdated_start: float,
        now_ts: float,
        zone_id: str,
        events: list[AnalyticsEvent],
    ) -> None:
        cur = st.active_episode
        if cur is not None and cur.activity_state == new_state and cur.state_reason == reason:
            cur.last_seen_at = now_ts
            return

        if cur is not None and not cur.is_closed:
            cur.last_seen_at = max(cur.started_at, backdated_start)
            cur.is_closed = True
            self._closed_episodes.append(cur)
            events.append(
                AnalyticsEvent(
                    event_type=AnalyticsEventType.STAFF_STATE_ENDED,
                    timestamp=now_ts,
                    zone_id=zone_id,
                    payload=copy.copy(cur).to_dict(),
                )
            )

        new_ep = StaffStateEpisode(
            episode_id=self._next_episode_id(),
            staff_id=st.staff_id,
            zone_id=zone_id,
            activity_state=new_state,
            state_reason=reason,
            started_at=backdated_start,
            last_seen_at=now_ts,
        )
        st.active_episode = new_ep
        events.append(
            AnalyticsEvent(
                event_type=AnalyticsEventType.STAFF_STATE_STARTED,
                timestamp=now_ts,
                zone_id=zone_id,
                payload=copy.copy(new_ep).to_dict(),
            )
        )

    def get_summary(self, staff_id: str, as_of: float | None = None) -> StaffMovementSummary:
        st = self._staff.get(staff_id)
        ref_ts = as_of if as_of is not None else (st.last_seen_ts if st else 0.0)

        dist = sum(h.distance_m for h in self._closed_hours if h.staff_id == staff_id)
        if st is not None and st.current_hour_bucket is not None:
            dist += st.current_hour_bucket.distance_m

        eps = [e for e in self._closed_episodes if e.staff_id == staff_id]
        if st is not None and st.active_episode is not None:
            eps.append(st.active_episode)

        active_sec = sum(e.effective_duration_sec(ref_ts) for e in eps if e.activity_state == "active")
        idle_sec = sum(e.effective_duration_sec(ref_ts) for e in eps if e.activity_state == "idle")
        breaks = [e.effective_duration_sec(ref_ts) for e in eps if e.activity_state == "break"]

        return StaffMovementSummary(
            staff_id=staff_id,
            current_state=(st.active_episode.activity_state if (st and st.active_episode) else "active"),
            total_distance_m=round(dist, 2),
            active_sec=active_sec,
            idle_sec=idle_sec,
            break_count=len(breaks),
            total_break_sec=sum(breaks),
            longest_break_sec=max(breaks) if breaks else 0.0,
        )

    def get_all_summaries(self, as_of: float | None = None) -> list[StaffMovementSummary]:
        return [self.get_summary(sid, as_of=as_of) for sid in sorted(self._staff.keys())]

    def get_hourly_distances(self, staff_id: str | None = None) -> list[StaffHourlyDistance]:
        out = list(self._closed_hours)
        for st in self._staff.values():
            if st.current_hour_bucket is not None:
                out.append(st.current_hour_bucket)
        if staff_id is not None:
            out = [h for h in out if h.staff_id == staff_id]
        return sorted(out, key=lambda h: (h.staff_id, h.hour_bucket_start))
