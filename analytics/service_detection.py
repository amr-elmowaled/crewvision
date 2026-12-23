"""KPI #2: Service Detection, First-Contact Latency & Wait Compliance (SRS FR-4.1..4.5, FR-6.1..6.4)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from statistics import median
from typing import Callable

from analytics.models import (
    AnalyticsEvent,
    AnalyticsEventType,
    MappedScene,
    MappedTableSnapshot,
    ServiceVisit,
    TableSession,
)


@dataclass(frozen=True)
class ServiceDetectionConfig:
    """Configurable thresholds for KPI #2 (SRS Appendix A.6 & C)."""

    contact_radius_m: float = 0.75         # Waiter within 0.75 m of table footprint edge (excludes hallway walk-bys)
    tau_contact_sec: float = 4.0           # Continuous stopped contact >= 4 s confirms a real service visit
    max_contact_speed_mps: float = 0.45    # Waiter must slow down / stop (<= 0.45 m/s) to count as serving
    contact_flicker_grace_sec: float = 0.8 # Tolerate brief detector dropout before visit confirms
    visit_close_grace_sec: float = 5.0     # Waiter must stay away > 5 s to close an active visit
    first_contact_target_sec: float = 180.0  # 3-minute alert threshold if no waiter greeted table


@dataclass(frozen=True)
class ServiceLatencyStats:
    """Mean, median (p50), p90 latencies and first-contact SLA compliance rate."""

    total_visits: int
    occupied_table_visits: int
    first_contact_count: int
    first_contact_compliant_count: int
    first_contact_compliance_pct: float
    mean_first_contact_sec: float | None
    median_first_contact_sec: float | None
    mean_service_latency_sec: float | None
    median_service_latency_sec: float | None
    p90_service_latency_sec: float | None


@dataclass
class _ContactCandidate:
    staff_id: str
    table_id: str
    table_label: str
    zone_id: str
    started_at: float
    last_in_range_ts: float
    active_visit: ServiceVisit | None = None


def _table_distance(tbl: MappedTableSnapshot, px_m: float, py_m: float) -> float:
    if len(tbl.floor_polygon_m) >= 3:
        xs = [p[0] for p in tbl.floor_polygon_m]
        ys = [p[1] for p in tbl.floor_polygon_m]
        dx = max(0.0, min(xs) - px_m, px_m - max(xs))
        dy = max(0.0, min(ys) - py_m, py_m - max(ys))
        return math.hypot(dx, dy)
    return math.hypot(px_m - tbl.x_m, py_m - tbl.y_m)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


class ServiceDetectionProcessor:
    """Detects verified waiter-table stops (>= 3 s within 1.0 m) and computes wait latencies (KPI #2)."""

    def __init__(self, config: ServiceDetectionConfig | None = None) -> None:
        self.config = config or ServiceDetectionConfig()
        # Active or pending contact per staff_id (one waiter can only serve one table at a time)
        self._contacts: dict[str, _ContactCandidate] = {}
        self._current_table_by_staff: dict[str, str | None] = {}
        self._last_staff_kinematics: dict[str, tuple[float, float, float, float]] = {}  # sid -> (x, y, ts, ema_speed)
        self._completed_visits: list[ServiceVisit] = []
        self._visit_seq = 0
        self._last_visit_by_table: dict[str, ServiceVisit] = {}
        self._zone_last_ts: dict[str, float] = {}

    def _update_staff_speed(self, staff_id: str, x_m: float, y_m: float, ts: float) -> float:
        """Estimate smoothed walking speed (m/s) for a waiter to reject hallway walk-bys."""
        prev = self._last_staff_kinematics.get(staff_id)
        if prev is None:
            self._last_staff_kinematics[staff_id] = (x_m, y_m, ts, 0.0)
            return 0.0
        px, py, pts, prev_spd = prev
        dt = ts - pts
        if dt <= 1e-3:
            return prev_spd
        if dt > 5.0:
            # After a long gap/outage, reset speed cleanly
            self._last_staff_kinematics[staff_id] = (x_m, y_m, ts, 0.0)
            return 0.0
        inst_spd = math.hypot(x_m - px, y_m - py) / dt
        ema_spd = 0.5 * inst_spd + 0.5 * prev_spd if prev_spd > 0.0 else inst_spd
        self._last_staff_kinematics[staff_id] = (x_m, y_m, ts, ema_spd)
        return ema_spd

    def _next_visit_id(self) -> int:
        self._visit_seq += 1
        return self._visit_seq

    def _away_grace_sec(self, cand: _ContactCandidate) -> float:
        """Use 5 s close grace once a visit is active, and 0.8 s flicker grace while still pending."""
        return (
            self.config.visit_close_grace_sec
            if cand.active_visit is not None
            else self.config.contact_flicker_grace_sec
        )

    def process_scene(
        self,
        scene: MappedScene,
        active_session_lookup: Callable[[str], TableSession | None] | None = None,
    ) -> tuple[list[AnalyticsEvent], list[ServiceVisit]]:
        """Process one MappedScene and return (silver_events, newly_started_or_closed_visits)."""
        ts = float(scene.timestamp)
        zone_id = scene.zone_id
        if zone_id in self._zone_last_ts and ts < self._zone_last_ts[zone_id]:
            return [], []
        self._zone_last_ts[zone_id] = ts

        events: list[AnalyticsEvent] = []
        changed_visits: list[ServiceVisit] = []
        seen_staff: set[str] = set()

        for st in scene.staff:
            sid = st.staff_id
            seen_staff.add(sid)
            staff_speed = self._update_staff_speed(sid, st.x_m, st.y_m, ts)
            is_slow_or_stopped = staff_speed <= self.config.max_contact_speed_mps

            # Find nearest table within contact_radius_m
            nearest_tbl: MappedTableSnapshot | None = None
            best_dist = self.config.contact_radius_m
            for tbl in scene.tables:
                d = _table_distance(tbl, st.x_m, st.y_m)
                if d <= best_dist:
                    best_dist = d
                    nearest_tbl = tbl

            self._current_table_by_staff[sid] = nearest_tbl.label if nearest_tbl is not None else None
            cand = self._contacts.get(sid)

            if nearest_tbl is None:
                if cand is not None and (ts - cand.last_in_range_ts) > self._away_grace_sec(cand):
                    self._close_contact(sid, cand, ts, events, changed_visits)
                continue

            if cand is not None and cand.table_id != nearest_tbl.table_id:
                # Waiter moved directly to a different table -> close previous contact first
                self._close_contact(sid, cand, ts, events, changed_visits)
                cand = None

            if cand is None:
                # Only start a new service contact candidate when waiter actually slows down / stops
                if not is_slow_or_stopped:
                    continue
                cand = _ContactCandidate(
                    staff_id=sid,
                    table_id=nearest_tbl.table_id,
                    table_label=nearest_tbl.label,
                    zone_id=zone_id,
                    started_at=ts,
                    last_in_range_ts=ts,
                )
                self._contacts[sid] = cand
            else:
                if cand.active_visit is None and not is_slow_or_stopped:
                    # Waiter kept walking past without stopping -> cancel pending candidate
                    self._contacts.pop(sid, None)
                    continue
                cand.last_in_range_ts = ts
                if cand.active_visit is None and (ts - cand.started_at) >= self.config.tau_contact_sec:
                    visit = self._confirm_visit(cand, active_session_lookup)
                    cand.active_visit = visit
                    self._last_visit_by_table[visit.table_id] = visit
                    changed_visits.append(copy.copy(visit))
                    events.append(
                        AnalyticsEvent(
                            event_type=AnalyticsEventType.VISIT_STARTED,
                            timestamp=ts,
                            zone_id=zone_id,
                            payload=copy.copy(visit).to_dict(),
                        )
                    )

        # Close contacts for staff no longer visible in this zone past grace window
        for sid, cand in list(self._contacts.items()):
            if sid in seen_staff or cand.zone_id != zone_id:
                continue
            self._current_table_by_staff[sid] = None
            if (ts - cand.last_in_range_ts) > self._away_grace_sec(cand):
                self._close_contact(sid, cand, ts, events, changed_visits)

        return events, changed_visits

    def get_current_table_label(self, staff_id: str) -> str | None:
        """Return the label of the table a waiter is currently standing at, or None if on open floor."""
        return self._current_table_by_staff.get(staff_id)

    def _confirm_visit(
        self,
        cand: _ContactCandidate,
        active_session_lookup: Callable[[str], TableSession | None] | None,
    ) -> ServiceVisit:
        session = active_session_lookup(cand.table_id) if active_session_lookup is not None else None
        session_id: int | None = None
        latency_sec: float | None = None
        is_first_contact = False

        if session is not None:
            session_id = session.session_id
            latency_sec = max(0.0, cand.started_at - session.occupied_at)
            if session.first_contact_sec is None:
                session.first_contact_sec = int(round(latency_sec))
                is_first_contact = True

        return ServiceVisit(
            visit_id=self._next_visit_id(),
            zone_id=cand.zone_id,
            table_id=cand.table_id,
            table_label=cand.table_label,
            staff_id=cand.staff_id,
            started_at=cand.started_at,
            ended_at=None,
            session_id=session_id,
            service_latency_sec=latency_sec,
            is_first_contact=is_first_contact,
        )

    def _close_contact(
        self,
        staff_id: str,
        cand: _ContactCandidate,
        now_ts: float,
        events: list[AnalyticsEvent],
        changed_visits: list[ServiceVisit],
    ) -> None:
        self._contacts.pop(staff_id, None)
        if cand.active_visit is None:
            return
        visit = cand.active_visit
        visit.ended_at = cand.last_in_range_ts
        self._completed_visits.append(visit)
        self._last_visit_by_table[visit.table_id] = visit
        changed_visits.append(copy.copy(visit))
        events.append(
            AnalyticsEvent(
                event_type=AnalyticsEventType.VISIT_ENDED,
                timestamp=now_ts,
                zone_id=cand.zone_id,
                payload=copy.copy(visit).to_dict(),
            )
        )

    def get_all_visits(self) -> list[ServiceVisit]:
        active = [c.active_visit for c in self._contacts.values() if c.active_visit is not None]
        return list(self._completed_visits) + active

    def get_last_visit_for_table(self, table_id: str) -> ServiceVisit | None:
        return self._last_visit_by_table.get(str(table_id).strip())

    def get_tables_needing_attention(
        self,
        active_sessions: list[TableSession],
        as_of: float,
    ) -> list[tuple[TableSession, float]]:
        """Return (session, wait_sec) for occupied tables waiting > target with no first contact."""
        alerts: list[tuple[TableSession, float]] = []
        for sess in active_sessions:
            if sess.first_contact_sec is not None:
                continue
            wait_sec = sess.effective_duration_sec(as_of)
            if wait_sec > self.config.first_contact_target_sec:
                alerts.append((sess, wait_sec))
        return sorted(alerts, key=lambda item: item[1], reverse=True)

    def compute_stats(self, staff_id: str | None = None) -> ServiceLatencyStats:
        visits = self.get_all_visits()
        if staff_id is not None:
            visits = [v for v in visits if v.staff_id == staff_id]

        occ_visits = [v for v in visits if v.session_id is not None]
        fc_latencies = [v.service_latency_sec for v in occ_visits if v.is_first_contact and v.service_latency_sec is not None]
        srv_latencies = [v.service_latency_sec for v in occ_visits if v.service_latency_sec is not None]

        compliant = sum(1 for x in fc_latencies if x <= self.config.first_contact_target_sec)
        compliance_pct = (compliant / len(fc_latencies) * 100.0) if fc_latencies else 100.0

        return ServiceLatencyStats(
            total_visits=len(visits),
            occupied_table_visits=len(occ_visits),
            first_contact_count=len(fc_latencies),
            first_contact_compliant_count=compliant,
            first_contact_compliance_pct=round(compliance_pct, 1),
            mean_first_contact_sec=(sum(fc_latencies) / len(fc_latencies)) if fc_latencies else None,
            median_first_contact_sec=float(median(fc_latencies)) if fc_latencies else None,
            mean_service_latency_sec=(sum(srv_latencies) / len(srv_latencies)) if srv_latencies else None,
            median_service_latency_sec=float(median(srv_latencies)) if srv_latencies else None,
            p90_service_latency_sec=_percentile(srv_latencies, 90.0),
        )
