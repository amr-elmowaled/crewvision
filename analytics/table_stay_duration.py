"""KPI #4: Average Table Stay Duration & Debounced Table Occupancy (SRS FR-8.1..8.5, NFR-A4, NFR-R3)."""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
from enum import Enum
import math
from statistics import median
from typing import Mapping

from analytics.models import (
    AnalyticsEvent,
    AnalyticsEventType,
    CameraGap,
    MappedScene,
    MappedTableSnapshot,
    TableSession,
    normalize_id,
    safe_ui_table_id,
)


class TableOccupancyPhase(str, Enum):
    FREE = "free"
    PENDING_OCCUPIED = "pending_occupied"
    OCCUPIED = "occupied"
    PENDING_FREE = "pending_free"


@dataclass(frozen=True)
class StayDurationConfig:
    """Configurable thresholds for KPI #4 (SRS Appendix C & NFR-M4)."""

    tau_deb_sec: float = 10.0
    flicker_grace_sec: float = 1.0
    party_size_dwell_sec: float = 3.0
    outage_threshold_sec: float = 5.0
    post_outage_grace_sec: float = 1.5
    default_table_seats: int = 4
    max_completed_sessions: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.tau_deb_sec) or self.tau_deb_sec <= 0.0:
            raise ValueError("tau_deb_sec must be finite and > 0")
        if not math.isfinite(self.flicker_grace_sec) or not (0.0 <= self.flicker_grace_sec < self.tau_deb_sec):
            raise ValueError("flicker_grace_sec must be in [0, tau_deb_sec)")
        if not math.isfinite(self.party_size_dwell_sec) or self.party_size_dwell_sec < 0.0:
            raise ValueError("party_size_dwell_sec must be >= 0")
        if not math.isfinite(self.outage_threshold_sec) or self.outage_threshold_sec <= 0.0:
            raise ValueError("outage_threshold_sec must be > 0")
        if not math.isfinite(self.post_outage_grace_sec) or self.post_outage_grace_sec < 0.0:
            raise ValueError("post_outage_grace_sec must be >= 0")
        if self.default_table_seats < 1:
            raise ValueError("default_table_seats must be >= 1")


@dataclass(frozen=True)
class StayDurationSummary:
    """Aggregated stay duration & occupancy statistics for a table, zone, or whole venue."""

    scope_type: str  # "venue" | "zone" | "table"
    scope_id: str
    turns_count: int
    active_sessions_count: int
    mean_stay_sec: float | None
    median_stay_sec: float | None
    mean_stay_min: float | None
    median_stay_min: float | None
    occupied_sec: float
    valid_monitored_sec: float
    occupancy_pct: float
    total_completed_guests: int
    active_guests_now: int


@dataclass
class _ZoneRuntimeState:
    zone_id: str
    first_seen_ts: float | None = None
    last_seen_ts: float | None = None


@dataclass
class _TableRuntimeState:
    table_id: str
    zone_id: str
    ui_table_id: int
    label: str
    seats: int
    phase: TableOccupancyPhase = TableOccupancyPhase.FREE
    active_session: TableSession | None = None
    live_customer_count: int = 0
    display_guests: int = 0
    last_occupant_ids: frozenset[int] = frozenset()

    pending_start_ts: float | None = None
    dropout_since_ts: float | None = None
    pending_free_ts: float | None = None
    turnover_candidate_ts: float | None = None

    confirmed_peak_party: int = 0
    cand_party_size: int = 0
    cand_party_since_ts: float | None = None

    pending_outage_sec: float = 0.0
    outage_anchor_free_ts: float | None = None
    post_outage_grace_until: float | None = None


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


class TableStayDurationProcessor:
    """Pure-Python 4-phase debounced table occupancy & stay duration processor (KPI #4)."""

    def __init__(self, config: StayDurationConfig | None = None) -> None:
        self.config = config or StayDurationConfig()
        self._zones: dict[str, _ZoneRuntimeState] = {}
        self._tables: dict[str, _TableRuntimeState] = {}
        self._used_ui_ids: set[int] = set()
        self._completed_sessions: deque[TableSession] = deque(maxlen=self.config.max_completed_sessions)
        self._camera_gaps: list[CameraGap] = []
        self._session_seq = 0
        self._gap_seq = 0

    def _next_session_id(self) -> int:
        self._session_seq += 1
        return self._session_seq

    def _next_gap_id(self) -> int:
        self._gap_seq += 1
        return self._gap_seq

    def _register_or_get_table(self, snap: MappedTableSnapshot) -> _TableRuntimeState:
        tid = normalize_id(snap.table_id, "table_id")
        if tid in self._tables:
            tstate = self._tables[tid]
            if snap.label:
                tstate.label = snap.label
            if snap.seats >= 1:
                tstate.seats = snap.seats
            return tstate

        fallback = 1
        while fallback in self._used_ui_ids:
            fallback += 1
        ui_id = safe_ui_table_id(tid, fallback)
        if ui_id in self._used_ui_ids:
            ui_id = fallback
        self._used_ui_ids.add(ui_id)

        tstate = _TableRuntimeState(
            table_id=tid,
            zone_id=snap.zone_id,
            ui_table_id=ui_id,
            label=snap.label or f"Table {ui_id:02d}",
            seats=snap.seats or self.config.default_table_seats,
        )
        self._tables[tid] = tstate
        return tstate

    def _update_party_size(self, tstate: _TableRuntimeState, n: int, ts: float) -> bool:
        """Return True if confirmed_peak_party increased after sustained dwell."""
        eff_dwell = min(self.config.party_size_dwell_sec, self.config.tau_deb_sec)
        if n <= tstate.confirmed_peak_party:
            tstate.cand_party_size = 0
            tstate.cand_party_since_ts = None
            return False

        if eff_dwell == 0.0:
            tstate.confirmed_peak_party = n
            tstate.cand_party_size = 0
            tstate.cand_party_since_ts = None
            return True

        if tstate.cand_party_since_ts is None:
            tstate.cand_party_size = n
            tstate.cand_party_since_ts = ts
            return False

        # Track the minimum count sustained continuously during the candidate window
        tstate.cand_party_size = min(tstate.cand_party_size, n)
        if tstate.cand_party_size <= tstate.confirmed_peak_party:
            tstate.cand_party_size = n
            tstate.cand_party_since_ts = ts
            return False

        if (ts - tstate.cand_party_since_ts) >= eff_dwell:
            tstate.confirmed_peak_party = tstate.cand_party_size
            tstate.cand_party_size = 0
            tstate.cand_party_since_ts = None
            return True
        return False

    def process_scene(self, scene: MappedScene) -> tuple[list[AnalyticsEvent], list[CameraGap]]:
        """Process one MappedScene and return (silver_events, new_camera_gaps)."""
        ts = float(scene.timestamp)
        if not math.isfinite(ts):
            raise ValueError("Scene timestamp must be finite")

        zone_id = normalize_id(scene.zone_id, "zone_id")
        zstate = self._zones.get(zone_id)
        if zstate is None:
            zstate = _ZoneRuntimeState(zone_id=zone_id, first_seen_ts=ts)
            self._zones[zone_id] = zstate

        # Monotonic timestamp guard per zone
        if zstate.last_seen_ts is not None and ts < zstate.last_seen_ts:
            return [], []

        events: list[AnalyticsEvent] = []
        new_gaps: list[CameraGap] = []

        # 1. Camera Outage Detection (SRS NFR-R3)
        if zstate.last_seen_ts is not None and (ts - zstate.last_seen_ts) > self.config.outage_threshold_sec:
            gap_start = zstate.last_seen_ts
            gap = CameraGap(
                gap_id=self._next_gap_id(),
                zone_id=zone_id,
                gap_start=gap_start,
                gap_end=ts,
                duration_sec=ts - gap_start,
            )
            self._camera_gaps.append(gap)
            new_gaps.append(gap)
            events.append(
                AnalyticsEvent(
                    event_type=AnalyticsEventType.CAMERA_GAP_RECORDED,
                    timestamp=ts,
                    zone_id=zone_id,
                    payload=gap.to_dict(),
                )
            )
            for tstate in self._tables.values():
                if tstate.zone_id != zone_id:
                    continue
                if tstate.phase == TableOccupancyPhase.PENDING_OCCUPIED:
                    self._reset_table_to_free(tstate)
                elif tstate.phase in (TableOccupancyPhase.OCCUPIED, TableOccupancyPhase.PENDING_FREE):
                    if tstate.outage_anchor_free_ts is None:
                        tstate.outage_anchor_free_ts = (
                            tstate.pending_free_ts
                            if (tstate.phase == TableOccupancyPhase.PENDING_FREE and tstate.pending_free_ts is not None)
                            else gap_start
                        )
                    tstate.pending_outage_sec += gap.duration_sec
                    tstate.post_outage_grace_until = ts + self.config.post_outage_grace_sec
                    tstate.phase = TableOccupancyPhase.OCCUPIED
                    tstate.pending_free_ts = None
                    tstate.turnover_candidate_ts = None

        zstate.last_seen_ts = ts
        customer_ids_in_scene = {c.track_id for c in scene.customers}

        # 2. Per-table 4-phase debounce state machine
        for tsnap in scene.tables:
            tstate = self._register_or_get_table(tsnap)
            customer_ids = frozenset(tsnap.occupant_track_ids)
            n = len(customer_ids)

            # Handle post-outage reconnect grace window (guards against tracker min_hits=2 empty frame #1)
            if tstate.post_outage_grace_until is not None and tstate.active_session is not None:
                if n >= 1:
                    tstate.active_session.outage_sec += tstate.pending_outage_sec
                    tstate.pending_outage_sec = 0.0
                    tstate.outage_anchor_free_ts = None
                    tstate.post_outage_grace_until = None
                    events.append(
                        AnalyticsEvent(
                            event_type=AnalyticsEventType.SESSION_UPDATED,
                            timestamp=ts,
                            zone_id=zone_id,
                            payload=copy.copy(tstate.active_session).to_dict(),
                        )
                    )
                elif ts <= tstate.post_outage_grace_until:
                    continue
                else:
                    tstate.post_outage_grace_until = None
                    tstate.phase = TableOccupancyPhase.PENDING_FREE
                    tstate.pending_free_ts = ts
                    tstate.live_customer_count = 0
                    continue

            if tstate.phase == TableOccupancyPhase.FREE:
                self._step_free(tstate, customer_ids, n, ts, events)
            elif tstate.phase == TableOccupancyPhase.PENDING_OCCUPIED:
                self._step_pending_occupied(tstate, customer_ids, n, ts, zone_id, events)
            elif tstate.phase == TableOccupancyPhase.OCCUPIED:
                self._step_occupied(tstate, customer_ids, n, ts, zone_id, events)
            elif tstate.phase == TableOccupancyPhase.PENDING_FREE:
                self._step_pending_free(tstate, customer_ids, customer_ids_in_scene, n, ts, zone_id, events)

        return events, new_gaps

    def _reset_table_to_free(self, tstate: _TableRuntimeState) -> None:
        tstate.phase = TableOccupancyPhase.FREE
        tstate.active_session = None
        tstate.live_customer_count = 0
        tstate.display_guests = 0
        tstate.last_occupant_ids = frozenset()
        tstate.pending_start_ts = None
        tstate.dropout_since_ts = None
        tstate.pending_free_ts = None
        tstate.turnover_candidate_ts = None
        tstate.confirmed_peak_party = 0
        tstate.cand_party_size = 0
        tstate.cand_party_since_ts = None
        tstate.pending_outage_sec = 0.0
        tstate.outage_anchor_free_ts = None
        tstate.post_outage_grace_until = None

    def _step_free(
        self,
        tstate: _TableRuntimeState,
        customer_ids: frozenset[int],
        n: int,
        ts: float,
        events: list[AnalyticsEvent],
    ) -> None:
        tstate.live_customer_count = 0
        tstate.display_guests = 0
        if n == 0:
            return
        tstate.phase = TableOccupancyPhase.PENDING_OCCUPIED
        tstate.pending_start_ts = ts
        tstate.dropout_since_ts = None
        tstate.last_occupant_ids = customer_ids
        tstate.confirmed_peak_party = 1
        eff_dwell = min(self.config.party_size_dwell_sec, self.config.tau_deb_sec)
        if n > 1:
            if eff_dwell == 0.0:
                tstate.confirmed_peak_party = n
            else:
                tstate.cand_party_size = n
                tstate.cand_party_since_ts = ts

    def _step_pending_occupied(
        self,
        tstate: _TableRuntimeState,
        customer_ids: frozenset[int],
        n: int,
        ts: float,
        zone_id: str,
        events: list[AnalyticsEvent],
    ) -> None:
        if n >= 1:
            tstate.dropout_since_ts = None
            tstate.last_occupant_ids = customer_ids
            self._update_party_size(tstate, n, ts)
            if tstate.pending_start_ts is not None and (ts - tstate.pending_start_ts) >= self.config.tau_deb_sec:
                session = TableSession(
                    session_id=self._next_session_id(),
                    zone_id=zone_id,
                    table_id=tstate.table_id,
                    label=tstate.label,
                    occupied_at=tstate.pending_start_ts,
                    party_size=max(1, tstate.confirmed_peak_party),
                )
                tstate.active_session = session
                tstate.phase = TableOccupancyPhase.OCCUPIED
                tstate.live_customer_count = n
                tstate.display_guests = n
                tstate.pending_start_ts = None
                tstate.dropout_since_ts = None
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_OPENED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(session).to_dict(),
                    )
                )
        else:
            tstate.cand_party_size = 0
            tstate.cand_party_since_ts = None
            if tstate.dropout_since_ts is None:
                tstate.dropout_since_ts = ts
            if (ts - tstate.dropout_since_ts) > self.config.flicker_grace_sec:
                self._reset_table_to_free(tstate)

    def _step_occupied(
        self,
        tstate: _TableRuntimeState,
        customer_ids: frozenset[int],
        n: int,
        ts: float,
        zone_id: str,
        events: list[AnalyticsEvent],
    ) -> None:
        assert tstate.active_session is not None
        if n >= 1:
            tstate.live_customer_count = n
            tstate.display_guests = n
            tstate.last_occupant_ids = customer_ids
            if self._update_party_size(tstate, n, ts) and tstate.confirmed_peak_party > tstate.active_session.party_size:
                tstate.active_session.party_size = tstate.confirmed_peak_party
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_UPDATED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(tstate.active_session).to_dict(),
                    )
                )
        else:
            tstate.phase = TableOccupancyPhase.PENDING_FREE
            tstate.pending_free_ts = ts
            tstate.turnover_candidate_ts = None
            tstate.live_customer_count = 0
            tstate.cand_party_size = 0
            tstate.cand_party_since_ts = None

    def _step_pending_free(
        self,
        tstate: _TableRuntimeState,
        customer_ids: frozenset[int],
        customer_ids_in_scene: set[int],
        n: int,
        ts: float,
        zone_id: str,
        events: list[AnalyticsEvent],
    ) -> None:
        assert tstate.active_session is not None
        if n == 0:
            tstate.turnover_candidate_ts = None
            tstate.cand_party_size = 0
            tstate.cand_party_since_ts = None
            if tstate.pending_free_ts is not None and (ts - tstate.pending_free_ts) >= self.config.tau_deb_sec:
                if tstate.outage_anchor_free_ts is not None:
                    tstate.active_session.freed_at = tstate.outage_anchor_free_ts
                    tstate.active_session.closed_during_outage = True
                else:
                    tstate.active_session.freed_at = tstate.pending_free_ts
                closed = tstate.active_session
                self._completed_sessions.append(closed)
                self._reset_table_to_free(tstate)
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_CLOSED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(closed).to_dict(),
                    )
                )
            return

        # Customers present during PENDING_FREE: check fast turnover vs same party returning
        if tstate.turnover_candidate_ts is not None:
            is_verified_new_party = customer_ids.isdisjoint(tstate.last_occupant_ids)
        else:
            is_verified_new_party = (
                bool(tstate.last_occupant_ids)
                and customer_ids.isdisjoint(tstate.last_occupant_ids)
                and tstate.last_occupant_ids.issubset(customer_ids_in_scene)
            )

        if not is_verified_new_party:
            # Same party (occlusion recovery or brief leave)
            if tstate.pending_outage_sec > 0.0:
                tstate.active_session.outage_sec += tstate.pending_outage_sec
                tstate.pending_outage_sec = 0.0
                tstate.outage_anchor_free_ts = None
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_UPDATED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(tstate.active_session).to_dict(),
                    )
                )
            tstate.phase = TableOccupancyPhase.OCCUPIED
            tstate.pending_free_ts = None
            tstate.turnover_candidate_ts = None
            tstate.live_customer_count = n
            tstate.display_guests = n
            tstate.last_occupant_ids = customer_ids
            if self._update_party_size(tstate, n, ts) and tstate.confirmed_peak_party > tstate.active_session.party_size:
                tstate.active_session.party_size = tstate.confirmed_peak_party
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_UPDATED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(tstate.active_session).to_dict(),
                    )
                )
        else:
            # Verified new party sitting immediately after previous party walked away
            if tstate.turnover_candidate_ts is None:
                tstate.turnover_candidate_ts = ts
            if (ts - tstate.turnover_candidate_ts) >= self.config.tau_deb_sec:
                # Close old session at departure onset & open new session at new party arrival onset
                old_session = tstate.active_session
                old_session.freed_at = tstate.pending_free_ts or tstate.turnover_candidate_ts
                self._completed_sessions.append(old_session)
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_CLOSED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(old_session).to_dict(),
                    )
                )
                new_session = TableSession(
                    session_id=self._next_session_id(),
                    zone_id=zone_id,
                    table_id=tstate.table_id,
                    label=tstate.label,
                    occupied_at=tstate.turnover_candidate_ts,
                    party_size=max(1, n),
                )
                tstate.active_session = new_session
                tstate.phase = TableOccupancyPhase.OCCUPIED
                tstate.pending_free_ts = None
                tstate.turnover_candidate_ts = None
                tstate.pending_outage_sec = 0.0
                tstate.outage_anchor_free_ts = None
                tstate.confirmed_peak_party = max(1, n)
                tstate.live_customer_count = n
                tstate.display_guests = n
                tstate.last_occupant_ids = customer_ids
                events.append(
                    AnalyticsEvent(
                        event_type=AnalyticsEventType.SESSION_OPENED,
                        timestamp=ts,
                        zone_id=zone_id,
                        payload=copy.copy(new_session).to_dict(),
                    )
                )

    # ------------------------------------------------------------------
    # Query & Aggregation Helpers (FR-8.4, FR-8.5, Cross-KPI Lookups)
    # ------------------------------------------------------------------

    def get_active_session(self, table_id: str | int) -> TableSession | None:
        tstate = self._tables.get(normalize_id(table_id, "table_id"))
        return tstate.active_session if tstate else None

    def get_active_sessions(self) -> list[TableSession]:
        return [t.active_session for t in self._tables.values() if t.active_session is not None]

    def get_completed_sessions(self) -> list[TableSession]:
        return list(self._completed_sessions)

    def get_camera_gaps(self, zone_id: str | None = None) -> list[CameraGap]:
        if zone_id is None:
            return list(self._camera_gaps)
        zid = normalize_id(zone_id, "zone_id")
        return [g for g in self._camera_gaps if g.zone_id == zid]

    def get_table_runtime_info(self, table_id: str | int) -> dict[str, object] | None:
        tstate = self._tables.get(normalize_id(table_id, "table_id"))
        if tstate is None:
            return None
        return {
            "table_id": tstate.table_id,
            "ui_table_id": tstate.ui_table_id,
            "zone_id": tstate.zone_id,
            "label": tstate.label,
            "seats": tstate.seats,
            "phase": tstate.phase.value,
            "display_guests": tstate.display_guests,
            "active_session": tstate.active_session,
        }

    def all_table_ids(self) -> list[str]:
        return sorted(self._tables.keys(), key=lambda tid: self._tables[tid].ui_table_id)

    def summarize(
        self,
        scope_type: str = "venue",
        scope_id: str = "all",
        period_start: float | None = None,
        period_end: float | None = None,
        as_of: float | None = None,
    ) -> StayDurationSummary:
        """Compute mean/median stay duration, turns_count, and outage-excluded occupancy_pct."""
        if scope_type == "table":
            target_tables = [t for tid, t in self._tables.items() if tid == normalize_id(scope_id, "table_id")]
        elif scope_type == "zone":
            zid = normalize_id(scope_id, "zone_id")
            target_tables = [t for t in self._tables.values() if t.zone_id == zid]
        else:
            target_tables = list(self._tables.values())

        target_ids = {t.table_id for t in target_tables}
        ref_end = as_of
        if ref_end is None:
            seen_ends = [z.last_seen_ts for z in self._zones.values() if z.last_seen_ts is not None]
            ref_end = max(seen_ends) if seen_ends else 0.0

        p_end = period_end if period_end is not None else ref_end
        if period_start is not None:
            p_start = period_start
        else:
            seen_starts = [z.first_seen_ts for z in self._zones.values() if z.first_seen_ts is not None]
            p_start = min(seen_starts) if seen_starts else p_end

        completed = [
            s
            for s in self._completed_sessions
            if s.table_id in target_ids
            and s.freed_at is not None
            and (p_start <= s.freed_at <= p_end)
        ]
        active = [t.active_session for t in target_tables if t.active_session is not None]

        durations = [s.duration_sec for s in completed]
        mean_sec = (sum(durations) / len(durations)) if durations else None
        med_sec = float(median(durations)) if durations else None

        # Compute outage-excluded valid_monitored_sec & occupied_sec across target tables
        valid_monitored = 0.0
        occupied_sec = 0.0
        for tstate in target_tables:
            zstate = self._zones.get(tstate.zone_id)
            if zstate is None or zstate.first_seen_ts is None or zstate.last_seen_ts is None:
                continue
            win_start = max(p_start, zstate.first_seen_ts)
            win_end = min(p_end, max(zstate.last_seen_ts, ref_end))
            if win_end <= win_start:
                continue
            zone_gaps = [g for g in self._camera_gaps if g.zone_id == tstate.zone_id]
            gap_sec = sum(_overlap(win_start, win_end, g.gap_start, g.gap_end or win_end) for g in zone_gaps)
            valid_monitored += max(0.0, (win_end - win_start) - gap_sec)

            # Sum overlap of completed + active sessions on this table minus overlapping camera gaps
            tbl_sessions = [s for s in self._completed_sessions if s.table_id == tstate.table_id]
            if tstate.active_session is not None:
                tbl_sessions.append(tstate.active_session)
            for sess in tbl_sessions:
                s_end = sess.freed_at if sess.freed_at is not None else win_end
                ov_start = max(win_start, sess.occupied_at)
                ov_end = min(win_end, s_end)
                if ov_end > ov_start:
                    sess_gap = sum(_overlap(ov_start, ov_end, g.gap_start, g.gap_end or win_end) for g in zone_gaps)
                    occupied_sec += max(0.0, (ov_end - ov_start) - sess_gap)

        occ_pct = (occupied_sec / valid_monitored * 100.0) if valid_monitored > 0.0 else 0.0
        occ_pct = max(0.0, min(100.0, occ_pct))

        return StayDurationSummary(
            scope_type=scope_type,
            scope_id=scope_id,
            turns_count=len(completed),
            active_sessions_count=len(active),
            mean_stay_sec=mean_sec,
            median_stay_sec=med_sec,
            mean_stay_min=(mean_sec / 60.0) if mean_sec is not None else None,
            median_stay_min=(med_sec / 60.0) if med_sec is not None else None,
            occupied_sec=occupied_sec,
            valid_monitored_sec=valid_monitored,
            occupancy_pct=occ_pct,
            total_completed_guests=sum(s.party_size for s in completed),
            active_guests_now=sum(t.display_guests for t in target_tables if t.active_session is not None),
        )
