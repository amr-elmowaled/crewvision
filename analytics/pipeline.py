"""Unified AnalyticsPipeline orchestrating SceneMapper and all 6 Semester 1 KPI processors."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from analytics.models import AnalyticsEvent, AnalyticsEventType, MappedScene, safe_ui_table_id
from analytics.scene_mapper import SceneMapper
from analytics.service_detection import ServiceDetectionConfig, ServiceDetectionProcessor
from analytics.staff_attendance import StaffAttendanceConfig, StaffAttendanceProcessor
from analytics.staff_movement import StaffMovementConfig, StaffMovementProcessor
from analytics.staff_table_assignment import StaffTableAssignmentProcessor
from analytics.table_stay_duration import StayDurationConfig, TableStayDurationProcessor
from analytics.unique_customers import UniqueCustomerCountProcessor
from ui.data_models import (
    AlertItem,
    AnalyticsSnapshot,
    HeatmapPoint,
    OverviewSnapshot,
    StaffActivityRow,
    StaffFloorMarker,
    StaffMemberDetail,
    StaffSnapshot,
    TableActivityEvent,
    TableAnalyticsRow,
    TableState,
    TableStatus,
    TablesSnapshot,
    TimeSeriesPoint,
    ZonePresenceSegment,
)
from vision.vision_objects import Scene

_AVATAR_PALETTE = ("#0F9D8A", "#2563EB", "#7C3AED", "#D97706", "#DC2626", "#0891B2")


@dataclass(frozen=True)
class AnalyticsConfig:
    """Top-level configuration bundle for all 6 KPI processors (SRS NFR-M4)."""

    seat_distance_m: float = 0.65
    ema_alpha: float = 0.35
    stay_duration: StayDurationConfig = field(default_factory=StayDurationConfig)
    staff_movement: StaffMovementConfig = field(default_factory=StaffMovementConfig)
    service_detection: ServiceDetectionConfig = field(default_factory=ServiceDetectionConfig)
    staff_attendance: StaffAttendanceConfig = field(default_factory=StaffAttendanceConfig)
    zone_capacities: Mapping[str, int] = field(default_factory=dict)
    default_zone_capacity: int = 40


@dataclass(frozen=True)
class PipelineTickResult:
    """Output of processing a single Scene through the 2D mapper and all 6 KPIs."""

    mapped_scene: MappedScene
    events: tuple[AnalyticsEvent, ...]


def _format_clock(ts: float) -> str:
    dt = datetime.fromtimestamp(ts)
    hour = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{hour}:{dt.minute:02d} {ampm}"


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    return name[:2].upper() if name else "ST"


class AnalyticsPipeline:
    """Single-entry real-time pipeline: Scene -> 2D MappedScene -> 6 KPIs -> Silver Events + UI Adapters."""

    def __init__(
        self,
        scene_mapper: SceneMapper | None = None,
        config: AnalyticsConfig | None = None,
        staff_names: Mapping[str, str] | None = None,
        staff_roles: Mapping[str, str] | None = None,
        table_assignments: Mapping[str, Iterable[str | int]] | None = None,
    ) -> None:
        self.config = config or AnalyticsConfig()
        self.mapper = scene_mapper or SceneMapper(
            seat_distance_m=self.config.seat_distance_m,
            ema_alpha=self.config.ema_alpha,
        )

        # 6 Core Semester 1 KPI Processors
        self.table_stay = TableStayDurationProcessor(self.config.stay_duration)               # KPI #4
        self.service_detection = ServiceDetectionProcessor(self.config.service_detection)     # KPI #2
        self.unique_customers = UniqueCustomerCountProcessor(                                 # KPI #3
            zone_capacities=self.config.zone_capacities,
            default_capacity=self.config.default_zone_capacity,
        )
        self.staff_movement = StaffMovementProcessor(self.config.staff_movement)              # KPI #1
        self.staff_attendance = StaffAttendanceProcessor(self.config.staff_attendance)        # KPI #5
        self.staff_tables = StaffTableAssignmentProcessor(                                    # KPI #6
            assignments=table_assignments,
            table_labels={t.table_id: t.label for t in self.mapper.get_configured_tables()},
        )

        self._staff_names: dict[str, str] = dict(staff_names or {})
        self._staff_roles: dict[str, str] = dict(staff_roles or {})
        self._last_timestamp: float = 0.0
        self._last_mapped_scene: MappedScene | None = None
        self._table_activity_log: dict[int, deque[TableActivityEvent]] = {}
        self._customer_series: deque[TimeSeriesPoint] = deque(maxlen=40)
        self._occupied_series: deque[TimeSeriesPoint] = deque(maxlen=40)
        self._last_series_ts: float = 0.0
        self._heatmap_grid: dict[tuple[int, int], int] = {}

    def reload_config_file(self, config_path: str | Path) -> None:
        """Reload updated 2D calibration and configured tables from vision/config.json."""
        import json

        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.mapper.reload_config(data)
        for tbl in self.mapper.get_configured_tables():
            self.staff_tables.set_table_label(tbl.table_id, tbl.label)

    @classmethod
    def from_config_file(
        cls,
        config_path: str | Path,
        config: AnalyticsConfig | None = None,
        staff_names: Mapping[str, str] | None = None,
        table_assignments: Mapping[str, Iterable[str | int]] | None = None,
    ) -> AnalyticsPipeline:
        cfg = config or AnalyticsConfig()
        mapper = SceneMapper.from_config_file(
            config_path,
            seat_distance_m=cfg.seat_distance_m,
            ema_alpha=cfg.ema_alpha,
        )
        return cls(
            scene_mapper=mapper,
            config=cfg,
            staff_names=staff_names,
            table_assignments=table_assignments,
        )

    def register_staff_profile(self, staff_id: str, name: str, role: str = "Server") -> None:
        self._staff_names[staff_id] = name
        self._staff_roles[staff_id] = role

    def assign_staff_tables(self, staff_id: str, table_ids: Iterable[str | int]) -> None:
        self.staff_tables.assign_tables(staff_id, table_ids)

    def process_scene(self, scene: Scene, smooth: bool = True) -> PipelineTickResult:
        """Map one raw Scene into 2D floor meters and run all 6 KPIs in dependency order."""
        mapped = self.mapper.map_scene(scene, smooth=smooth)
        return self.process_mapped_scene(mapped)

    def process_mapped_scene(self, mapped: MappedScene) -> PipelineTickResult:
        """Run all 6 KPIs directly on an already-mapped 2D scene (< 0.5 ms in RAM)."""
        self._last_timestamp = max(self._last_timestamp, mapped.timestamp)
        all_events: list[AnalyticsEvent] = []

        # Step 1 (KPI #4): Table occupancy sessions & camera outage gaps (upstream base for KPIs #2, #3, #1, #5)
        stay_events, new_gaps = self.table_stay.process_scene(mapped)
        all_events.extend(stay_events)

        # Step 2 (KPI #2): Service detection linked to active table sessions
        service_events, changed_visits = self.service_detection.process_scene(
            mapped,
            active_session_lookup=self.table_stay.get_active_session,
        )
        all_events.extend(service_events)

        # Step 3 (KPI #6): Staff-to-table assignment & distinct tables served
        if changed_visits:
            self.staff_tables.record_visits(changed_visits)

        # Step 4 (KPI #3): Unique customer count & zone crowdedness
        cust_events = self.unique_customers.process_scene(
            mapped,
            active_sessions=self.table_stay.get_active_sessions(),
        )
        all_events.extend(cust_events)

        # Step 5 (KPI #1): Staff movement distance & active/idle/break episodes
        move_events = self.staff_movement.process_scene(mapped, camera_gaps=new_gaps)
        all_events.extend(move_events)

        # Step 6 (KPI #5): Staff attendance, shift hours & zone timeline
        att_events = self.staff_attendance.process_scene(mapped, camera_gaps=new_gaps)
        all_events.extend(att_events)

        self._last_mapped_scene = mapped
        self._record_ui_telemetry(mapped, all_events)

        return PipelineTickResult(mapped_scene=mapped, events=tuple(all_events))

    def _record_ui_telemetry(self, mapped: MappedScene, events: list[AnalyticsEvent]) -> None:
        """Record lightweight in-memory activity timeline, chart points, and heatmap cells for live UI."""
        ts = mapped.timestamp
        for ev in events:
            et = ev.event_type
            p = ev.payload
            if et == AnalyticsEventType.SESSION_OPENED:
                ui_tid = safe_ui_table_id(p.get("table_id"), 1)
                log = self._table_activity_log.setdefault(ui_tid, deque(maxlen=25))
                log.appendleft(
                    TableActivityEvent(
                        _format_clock(float(p.get("occupied_at", ts))),
                        f"Guests seated (party of {p.get('party_size', 1)})",
                    )
                )
            elif et == AnalyticsEventType.SESSION_CLOSED:
                ui_tid = safe_ui_table_id(p.get("table_id"), 1)
                mins = int(round(float(p.get("duration_sec", 0.0)) / 60.0))
                log = self._table_activity_log.setdefault(ui_tid, deque(maxlen=25))
                log.appendleft(
                    TableActivityEvent(
                        _format_clock(float(p.get("freed_at", ts))),
                        f"Table vacated ({mins}m stay)",
                    )
                )
            elif et == AnalyticsEventType.VISIT_STARTED:
                ui_tid = safe_ui_table_id(p.get("table_id"), 1)
                sid = str(p.get("staff_id", "Staff"))
                sname = self._staff_names.get(sid, sid)
                log = self._table_activity_log.setdefault(ui_tid, deque(maxlen=25))
                log.appendleft(
                    TableActivityEvent(
                        _format_clock(float(p.get("started_at", ts))),
                        f"Staff visit observed ({sname})",
                    )
                )

        # Sample chart points every 5 seconds (or on first frame) for smooth live graphs
        if self._last_series_ts == 0.0 or (ts - self._last_series_ts) >= 5.0:
            self._last_series_ts = ts
            dt_now = datetime.fromtimestamp(ts)
            lbl = dt_now.strftime("%H:%M:%S")
            self._customer_series.append(TimeSeriesPoint(lbl, float(self.unique_customers.get_customers_now())))
            self._occupied_series.append(TimeSeriesPoint(lbl, float(len(self.table_stay.get_active_sessions()))))

            # Bin person positions into a 10x8 heatmap grid
            for person in (*mapped.staff, *mapped.customers):
                gx = min(9, max(0, int(person.norm_x * 10)))
                gy = min(7, max(0, int(person.norm_y * 8)))
                self._heatmap_grid[(gx, gy)] = self._heatmap_grid.get((gx, gy), 0) + 1

    # ------------------------------------------------------------------
    # Unified KPI Summary & PyQt6 UI Adapters (ui/data_models.py)
    # ------------------------------------------------------------------

    def get_kpi_summary(self, as_of: float | None = None) -> dict[str, Any]:
        """Return a clean dict snapshot covering all 6 Semester 1 KPIs."""
        ref_ts = as_of if as_of is not None else self._last_timestamp
        venue_stay = self.table_stay.summarize("venue", "all", as_of=ref_ts)
        service_stats = self.service_detection.compute_stats()
        return {
            "as_of": ref_ts,
            "kpi1_staff_movement": self.staff_movement.get_all_summaries(as_of=ref_ts),
            "kpi2_service_detection": service_stats,
            "kpi3_customers_now": self.unique_customers.get_customers_now(),
            "kpi3_unique_customer_visits": self.unique_customers.get_unique_customer_visits(
                self.table_stay.get_completed_sessions(),
                self.table_stay.get_active_sessions(),
            ),
            "kpi4_table_stay": venue_stay,
            "kpi5_staff_attendance": self.staff_attendance.get_all_latest_records(),
            "kpi6_staff_tables": self.staff_tables.get_all_staff_summaries(),
        }

    def build_table_states(self, as_of: float | None = None) -> list[TableState]:
        """Build live TableState cards for OverviewPage and TablesPage."""
        ref_ts = as_of if as_of is not None else self._last_timestamp
        attention_ids = {
            sess.table_id
            for sess, _ in self.service_detection.get_tables_needing_attention(
                self.table_stay.get_active_sessions(), ref_ts
            )
        }
        states: list[TableState] = []
        for idx, tid in enumerate(self.table_stay.all_table_ids()):
            info = self.table_stay.get_table_runtime_info(tid)
            if info is None:
                continue
            sess = info["active_session"]
            if sess is None:
                status = TableStatus.AVAILABLE
                guests = 0
                occ_min = 0
                since_lbl = None
            else:
                status = TableStatus.NEEDS_ATTENTION if tid in attention_ids else TableStatus.OCCUPIED
                guests = int(info["display_guests"])
                occ_min = int(round(sess.effective_duration_sec(ref_ts) / 60.0))
                since_lbl = _format_clock(sess.occupied_at)

            last_srv = self.staff_tables.get_last_serving_staff(tid)
            if last_srv is not None and (sess is None or last_srv[1] >= sess.occupied_at):
                last_sid, last_ts = last_srv
                last_min = max(0, int(round((ref_ts - last_ts) / 60.0)))
                last_name = self._staff_names.get(last_sid, last_sid)
            else:
                last_min = None
                last_name = None

            ui_tid = int(info["ui_table_id"])
            states.append(
                TableState(
                    table_id=ui_tid,
                    label=str(info["label"]),
                    seats=int(info["seats"]),
                    guests=guests,
                    status=status,
                    occupied_minutes=occ_min,
                    last_service_minutes_ago=last_min,
                    last_staff_name=last_name,
                    row=idx // 6,
                    col=idx % 6,
                    occupied_since_label=since_lbl,
                )
            )
        return states

    def build_table_analytics_rows(self, as_of: float | None = None) -> list[TableAnalyticsRow]:
        """Build per-table rows for AnalyticsPage."""
        ref_ts = as_of if as_of is not None else self._last_timestamp
        rows: list[TableAnalyticsRow] = []
        for idx, tid in enumerate(self.table_stay.all_table_ids()):
            info = self.table_stay.get_table_runtime_info(tid)
            if info is None:
                continue
            summ = self.table_stay.summarize("table", tid, as_of=ref_ts)
            rows.append(
                TableAnalyticsRow(
                    table_id=int(info["ui_table_id"]),
                    label=str(info["label"]),
                    occupancy_pct=int(round(summ.occupancy_pct)),
                    avg_stay_min=int(round(summ.mean_stay_min)) if summ.mean_stay_min is not None else 0,
                    turns_count=summ.turns_count,
                )
            )
        return rows

    def _staff_live_status_label(self, staff_id: str, on_floor: bool) -> str:
        """Return 'At Table XX' when standing within a table's zone, 'On floor' otherwise, or 'Off floor'."""
        if not on_floor:
            return "Off floor"
        tbl_lbl = self.service_detection.get_current_table_label(staff_id)
        if tbl_lbl:
            return f"At {tbl_lbl}"
        return "On floor"

    def build_staff_activity_rows(self, as_of: float | None = None) -> list[StaffActivityRow]:
        """Build per-staff KPI rows for AnalyticsPage."""
        ref_ts = as_of if as_of is not None else self._last_timestamp
        staff_ids = sorted(
            {r.staff_id for r in self.staff_attendance.get_all_latest_records()}
            | {s.staff_id for s in self.staff_movement.get_all_summaries(as_of=ref_ts)}
            | {s.staff_id for s in self.staff_tables.get_all_staff_summaries()}
        )
        rows: list[StaffActivityRow] = []
        for sid in staff_ids:
            move = self.staff_movement.get_summary(sid, as_of=ref_ts)
            att = self.staff_attendance.get_record(sid)
            tbl = self.staff_tables.get_staff_summary(sid)
            status = self._staff_live_status_label(sid, att.on_floor) if att else "Not seen"
            rows.append(
                StaffActivityRow(
                    staff_id=sid,
                    name=self._staff_names.get(sid, sid),
                    service_visits=tbl.occupied_table_visits,
                    active_minutes=int(round(move.active_sec / 60.0)),
                    idle_minutes=int(round(move.idle_sec / 60.0)),
                    assigned_tables=self.staff_tables.format_assigned_tables_label(sid),
                    attendance_status=status,
                    shift_hours=att.shift_hours if att else 0.0,
                    distance_meters=int(round(move.total_distance_m)),
                )
            )
        return rows

    def build_staff_member_details(self, as_of: float | None = None) -> list[StaffMemberDetail]:
        """Build per-staff cards & Gantt timeline segments for StaffPage."""
        details: list[StaffMemberDetail] = []
        for idx, rec in enumerate(self.staff_attendance.get_all_latest_records()):
            sid = rec.staff_id
            name = self._staff_names.get(sid, sid)
            tbl = self.staff_tables.get_staff_summary(sid)
            segments: list[ZonePresenceSegment] = []
            for iv in self.staff_attendance.get_zone_intervals(sid):
                dt_s = datetime.fromtimestamp(iv.started_at)
                dt_e = datetime.fromtimestamp(iv.ended_at)
                sh = dt_s.hour + dt_s.minute / 60.0 + dt_s.second / 3600.0
                eh = dt_e.hour + dt_e.minute / 60.0 + dt_e.second / 3600.0
                segments.append(ZonePresenceSegment(zone=iv.zone_name, start_hour=sh, end_hour=max(eh, sh + 0.01)))
            details.append(
                StaffMemberDetail(
                    staff_id=sid,
                    name=name,
                    initials=_initials(name),
                    role=self._staff_roles.get(sid, "Server"),
                    current_zone=rec.current_zone or "Unknown",
                    service_visits=tbl.occupied_table_visits,
                    on_floor=rec.on_floor,
                    first_observed=_format_clock(rec.first_seen_at),
                    tables_visited=tbl.distinct_tables_served_count,
                    avatar_color=_AVATAR_PALETTE[idx % len(_AVATAR_PALETTE)],
                    timeline_segments=segments,
                    status_label=self._staff_live_status_label(sid, rec.on_floor),
                )
            )
        return details

    def build_attention_alerts(self, as_of: float | None = None) -> list[AlertItem]:
        """Build live Needs Attention alert items for OverviewPage."""
        ref_ts = as_of if as_of is not None else self._last_timestamp
        alerts: list[AlertItem] = []
        for sess, wait_sec in self.service_detection.get_tables_needing_attention(
            self.table_stay.get_active_sessions(), ref_ts
        ):
            wait_min = int(round(wait_sec / 60.0))
            severity = "critical" if wait_sec >= self.config.service_detection.first_contact_target_sec * 2 else "warning"
            alerts.append(
                AlertItem(
                    severity=severity,
                    title=f"{sess.label} awaiting service",
                    description=f"Seated {wait_min}m ago ({sess.party_size} guests) with no waiter greeting yet",
                    target_type="table",
                    target_id=safe_ui_table_id(sess.table_id, 1),
                )
            )
        return alerts

    def build_overview_snapshot(
        self,
        branch_name: str = "Main Hall",
        selected_table_id: int | None = None,
        as_of: float | None = None,
    ) -> OverviewSnapshot:
        ref_ts = as_of if as_of is not None else self._last_timestamp
        tables = self.build_table_states(as_of=ref_ts)
        sel_tid = selected_table_id if any(t.table_id == selected_table_id for t in tables) else (tables[0].table_id if tables else 1)

        markers: list[StaffFloorMarker] = []
        if self._last_mapped_scene is not None:
            for st in self._last_mapped_scene.staff:
                name = self._staff_names.get(st.staff_id, st.staff_id)
                markers.append(
                    StaffFloorMarker(
                        staff_id=st.staff_id,
                        name=name,
                        initials=_initials(name),
                        role=self._staff_roles.get(st.staff_id, "Server"),
                        norm_x=st.norm_x,
                        norm_y=st.norm_y,
                    )
                )

        series = list(self._customer_series) or [TimeSeriesPoint(_format_clock(ref_ts or 0.0), 0.0)]
        zone_lbl = self._last_mapped_scene.zone_name if self._last_mapped_scene else "Camera 01"
        return OverviewSnapshot(
            branch_name=branch_name,
            period="Today",
            is_live=True,
            customers_now=self.unique_customers.get_customers_now(),
            staff_on_floor=self.staff_attendance.get_staff_on_floor_count(),
            tables=tables,
            staff_markers=markers,
            alerts=self.build_attention_alerts(as_of=ref_ts),
            customer_activity=series,
            cameras_online=1,
            cameras_offline=0,
            active_camera_label=f"{zone_lbl} (Live)",
            selected_table_id=sel_tid,
        )

    def build_tables_snapshot(
        self,
        branch_name: str = "Main Hall",
        selected_table_id: int | None = None,
        as_of: float | None = None,
    ) -> TablesSnapshot:
        ref_ts = as_of if as_of is not None else self._last_timestamp
        tables = self.build_table_states(as_of=ref_ts)
        sel_tid = selected_table_id if any(t.table_id == selected_table_id for t in tables) else (tables[0].table_id if tables else 1)
        activity_log = {tid: list(entries) for tid, entries in self._table_activity_log.items()}
        occ_series = list(self._occupied_series) or [TimeSeriesPoint(_format_clock(ref_ts or 0.0), 0.0)]
        return TablesSnapshot(
            branch_name=branch_name,
            is_live=True,
            current_time_label=_format_clock(ref_ts) if ref_ts > 0 else "Live",
            tables=tables,
            selected_table_id=sel_tid,
            activity_log=activity_log,
            occupancy_today=occ_series,
        )

    def build_staff_snapshot(
        self,
        branch_name: str = "Main Hall",
        selected_staff_id: str | None = None,
        as_of: float | None = None,
    ) -> StaffSnapshot:
        ref_ts = as_of if as_of is not None else self._last_timestamp
        members = self.build_staff_member_details(as_of=ref_ts)
        sel_sid = (
            selected_staff_id
            if any(m.staff_id == selected_staff_id for m in members)
            else (members[0].staff_id if members else "ST-001")
        )
        zones = sorted({m.current_zone for m in members if m.current_zone}) or ["Main Hall"]
        total_visits = self.service_detection.compute_stats().occupied_table_visits
        return StaffSnapshot(
            branch_name=branch_name,
            period="Today",
            registered_staff=len(members),
            on_floor_now=self.staff_attendance.get_staff_on_floor_count(),
            service_visits_today=total_visits,
            assigned_zones=len(zones),
            members=members,
            zones_order=zones,
            selected_staff_id=sel_sid,
        )

    def build_analytics_snapshot(
        self,
        branch_name: str = "Main Hall",
        as_of: float | None = None,
    ) -> AnalyticsSnapshot:
        ref_ts = as_of if as_of is not None else self._last_timestamp
        venue_stay = self.table_stay.summarize("venue", "all", as_of=ref_ts)
        srv_stats = self.service_detection.compute_stats()
        tbl_rows = self.build_table_analytics_rows(as_of=ref_ts)
        staff_rows = self.build_staff_activity_rows(as_of=ref_ts)

        unique_visits = self.unique_customers.get_unique_customer_visits(
            self.table_stay.get_completed_sessions(),
            self.table_stay.get_active_sessions(),
        )
        avg_stay_min = int(round(venue_stay.mean_stay_min)) if venue_stay.mean_stay_min is not None else 0
        occ_pct = int(round(venue_stay.occupancy_pct))

        max_heat = max(self._heatmap_grid.values(), default=1)
        heatmap_pts = [
            HeatmapPoint(
                norm_x=(gx + 0.5) / 10.0,
                norm_y=(gy + 0.5) / 8.0,
                intensity=round(cnt / max_heat, 2),
            )
            for (gx, gy), cnt in self._heatmap_grid.items()
        ]

        most_occ = ""
        if tbl_rows:
            top_t = max(tbl_rows, key=lambda r: (r.occupancy_pct, r.turns_count))
            most_occ = f"Most occupied: {top_t.label} ({top_t.occupancy_pct}% occupancy, {top_t.turns_count} turns)"

        hourly = list(self._customer_series) or [TimeSeriesPoint(_format_clock(ref_ts or 0.0), 0.0)]
        day_lbl = datetime.fromtimestamp(ref_ts).strftime("%a") if ref_ts > 0 else "Today"
        return AnalyticsSnapshot(
            branch_name=branch_name,
            date_range="Today (Live)",
            updated_label=f"Updated {_format_clock(ref_ts)}" if ref_ts > 0 else "Live",
            customer_visits=unique_visits,
            customer_visits_delta="Live",
            avg_occupancy_pct=occ_pct,
            avg_occupancy_delta="Live",
            avg_table_time_min=avg_stay_min,
            avg_table_time_delta="Live",
            service_visits=srv_stats.occupied_table_visits,
            service_visits_delta=f"{srv_stats.first_contact_compliance_pct:.0f}% SLA",
            hourly_visits=hourly,
            occupancy_by_day=[TimeSeriesPoint(day_lbl, float(occ_pct))],
            heatmap_points=heatmap_pts,
            staff_activity=staff_rows,
            table_breakdown=tbl_rows,
            peak_activity_summary=f"Live customers now: {self.unique_customers.get_customers_now()}",
            most_occupied_summary=most_occ,
            period_caption="live session",
            comparison_label="real-time analytics",
        )
