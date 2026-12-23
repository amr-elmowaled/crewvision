"""Comprehensive deterministic unit & integration tests for all 6 Semester 1 KPIs (APP-03)."""

from __future__ import annotations

import math

import pytest

from analytics import (
    AnalyticsEventType,
    AnalyticsPipeline,
    ConfiguredTable,
    MappedCustomer,
    MappedScene,
    MappedStaff,
    MappedTableSnapshot,
    SceneMapper,
)
from ui.data_models import TableStatus
from vision.simple_stream_generator import SimpleStreamGenerator
from vision.vision_objects import Scene, VPerson, VStaff


def _make_table(tid: str = "1", label: str = "Table 01", x_m: float = 5.8, y_m: float = 2.7) -> ConfiguredTable:
    return ConfiguredTable(
        table_id=tid,
        zone_id="51",
        label=label,
        x_m=x_m,
        y_m=y_m,
        norm_x=x_m / 8.0,
        norm_y=1.0 - y_m / 6.0,
        floor_polygon_m=(
            (x_m - 0.675, y_m + 0.45),
            (x_m + 0.675, y_m + 0.45),
            (x_m + 0.675, y_m - 0.45),
            (x_m - 0.675, y_m - 0.45),
        ),
    )


def _mapped_frame(
    ts: float,
    staff: list[MappedStaff] | None = None,
    customers: list[MappedCustomer] | None = None,
    table_occ: dict[str, tuple[int, ...]] | None = None,
    zone_id: str = "51",
    zone_name: str = "Main Hall",
) -> MappedScene:
    occ_map = table_occ or {}
    t1 = _make_table("1", "Table 01", 5.8, 2.7)
    t2 = _make_table("2", "Table 02", 2.2, 3.3)
    tables = (
        MappedTableSnapshot(
            table_id=t1.table_id,
            zone_id=zone_id,
            label=t1.label,
            x_m=t1.x_m,
            y_m=t1.y_m,
            norm_x=t1.norm_x,
            norm_y=t1.norm_y,
            occupant_track_ids=occ_map.get("1", ()),
            floor_polygon_m=t1.floor_polygon_m,
        ),
        MappedTableSnapshot(
            table_id=t2.table_id,
            zone_id=zone_id,
            label=t2.label,
            x_m=t2.x_m,
            y_m=t2.y_m,
            norm_x=t2.norm_x,
            norm_y=t2.norm_y,
            occupant_track_ids=occ_map.get("2", ()),
            floor_polygon_m=t2.floor_polygon_m,
        ),
    )
    return MappedScene(
        zone_id=zone_id,
        zone_name=zone_name,
        timestamp=ts,
        staff=tuple(staff or ()),
        customers=tuple(customers or ()),
        tables=tables,
    )


# ---------------------------------------------------------------------------
# KPI #4: Average Table Stay Duration & Occupancy
# ---------------------------------------------------------------------------


def test_kpi4_debounce_backdating_and_passerby_rejection() -> None:
    pipe = AnalyticsPipeline()
    t0 = 1_700_000_000.0

    # Walk-by customer for 4 seconds (< 10 s tau_deb) -> must NOT open a session
    for dt in range(0, 5):
        res = pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={"1": (101,)}))
        assert not any(e.event_type == AnalyticsEventType.SESSION_OPENED for e in res.events)

    # Leaves for 3 seconds (> flicker_grace_sec) -> cancels pending
    for dt in range(5, 9):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={}))
    assert pipe.table_stay.get_active_session("1") is None

    # Real party of 2 sits at t0 + 10 for 120 seconds (until t0 + 130)
    opened_events = []
    for dt in range(10, 130):
        res = pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={"1": (201, 202)}))
        opened_events.extend(e for e in res.events if e.event_type == AnalyticsEventType.SESSION_OPENED)

    assert len(opened_events) == 1
    sess = pipe.table_stay.get_active_session("1")
    assert sess is not None
    # Backdated to exact arrival onset t0 + 10 (NFR-A4 <= 5 s timing error!)
    assert sess.occupied_at == pytest.approx(t0 + 10.0)
    assert sess.party_size == 2

    # Party departs at t0 + 130 -> empty for 10 seconds -> closed with freed_at backdated to t0 + 130
    closed_events = []
    for dt in range(130, 142):
        res = pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={}))
        closed_events.extend(e for e in res.events if e.event_type == AnalyticsEventType.SESSION_CLOSED)

    assert len(closed_events) == 1
    assert pipe.table_stay.get_active_session("1") is None
    completed = pipe.table_stay.get_completed_sessions()
    assert len(completed) == 1
    assert completed[0].freed_at == pytest.approx(t0 + 130.0)
    assert completed[0].duration_sec == pytest.approx(120.0)

    summ = pipe.table_stay.summarize("table", "1", as_of=t0 + 141.0)
    assert summ.turns_count == 1
    assert summ.mean_stay_sec == pytest.approx(120.0)
    assert summ.median_stay_sec == pytest.approx(120.0)


def test_kpi4_camera_outage_excluded_and_min_hits_frame1_safe() -> None:
    pipe = AnalyticsPipeline()
    t0 = 1_700_000_000.0

    # Seat party at t0..t0+60
    for dt in range(0, 61):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={"1": (301, 302)}))
    assert pipe.table_stay.get_active_session("1") is not None

    # 30-second camera outage (t0+60 -> t0+90). Frame #1 after reconnect has empty occupants (ZoneTracker min_hits=2)!
    res1 = pipe.process_mapped_scene(_mapped_frame(t0 + 90.0, table_occ={}))
    assert any(e.event_type == AnalyticsEventType.CAMERA_GAP_RECORDED for e in res1.events)
    assert pipe.table_stay.get_active_session("1") is not None  # Must NOT close on Frame #1!

    # Frame #2 (t0+90.4) confirms party is still seated, and they keep dining until t0+119!
    pipe.process_mapped_scene(_mapped_frame(t0 + 90.4, table_occ={"1": (401, 402)}))
    sess = pipe.table_stay.get_active_session("1")
    assert sess is not None
    assert sess.outage_sec == pytest.approx(30.0)
    for dt in range(91, 120):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={"1": (401, 402)}))

    # Party leaves at t0+120 -> stays empty until t0+131
    for dt in range(120, 132):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={}))

    completed = pipe.table_stay.get_completed_sessions()
    assert len(completed) == 1
    # Raw span = 120 s, outage = 30 s -> effective monitored duration = 90 s (NFR-R3)
    assert completed[0].duration_sec == pytest.approx(90.0)


def test_kpi4_departure_during_camera_outage_anchors_pre_outage() -> None:
    pipe = AnalyticsPipeline()
    t0 = 1_700_000_000.0

    # Seated from t0 to t0+60
    for dt in range(0, 61):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={"1": (501,)}))
    assert pipe.table_stay.get_active_session("1") is not None

    # 10-minute camera outage (t0+60 -> t0+660), table is empty when camera returns
    for dt in range(660, 675):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={}))

    completed = pipe.table_stay.get_completed_sessions()
    assert len(completed) == 1
    assert completed[0].closed_during_outage is True
    assert completed[0].freed_at == pytest.approx(t0 + 60.0)
    assert completed[0].duration_sec == pytest.approx(60.0)


# ---------------------------------------------------------------------------
# KPI #1: Staff Movement & Idle / Break Time
# ---------------------------------------------------------------------------


def test_kpi1_jitter_suppression_walking_distance_idle_and_break() -> None:
    pipe = AnalyticsPipeline()
    t0 = 1_700_000_000.0

    # 1) Stationary waiter with +-0.04 m jitter for 40 s -> 0.0 m phantom distance + transitions to IDLE
    idle_started = False
    for dt in range(0, 41):
        jx = 2.0 + (0.04 if dt % 2 == 0 else -0.04)
        jy = 2.0 + (0.03 if dt % 2 == 0 else -0.03)
        st = MappedStaff("ST-001", 1, "51", jx, jy, jx / 8.0, 1.0 - jy / 6.0)
        res = pipe.process_mapped_scene(_mapped_frame(t0 + dt, staff=[st]))
        if any(
            e.event_type == AnalyticsEventType.STAFF_STATE_STARTED and e.payload.get("activity_state") == "idle"
            for e in res.events
        ):
            idle_started = True

    summ_idle = pipe.staff_movement.get_summary("ST-001", as_of=t0 + 40.0)
    assert summ_idle.total_distance_m == pytest.approx(0.0)
    assert idle_started is True
    assert summ_idle.current_state == "idle"
    assert summ_idle.idle_sec >= 39.0  # Backdated to when stillness began!

    # 2) Waiter walks 5.0 m in 5 seconds (1.0 m/s) -> switches back to ACTIVE and accumulates ~5.0 m
    for step in range(1, 6):
        x = 2.0 + float(step)
        st = MappedStaff("ST-001", 1, "51", x, 2.0, x / 8.0, 1.0 - 2.0 / 6.0)
        pipe.process_mapped_scene(_mapped_frame(t0 + 40.0 + step, staff=[st]))

    summ_walk = pipe.staff_movement.get_summary("ST-001", as_of=t0 + 45.0)
    assert summ_walk.current_state == "active"
    assert summ_walk.total_distance_m == pytest.approx(5.0, abs=0.2)

    # 3) Waiter leaves camera for 360 s (6 min >= 5 min break threshold) while camera stays online
    for dt in range(46, 410, 2):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, staff=[]))

    summ_brk = pipe.staff_movement.get_summary("ST-001", as_of=t0 + 408.0)
    assert summ_brk.current_state == "break"
    assert summ_brk.break_count == 1
    assert summ_brk.longest_break_sec >= 350.0


# ---------------------------------------------------------------------------
# KPI #2 & KPI #6: Service Detection, Wait Compliance & Staff-to-Table Assignment
# ---------------------------------------------------------------------------


def test_kpi2_and_kpi6_walkby_ignored_service_visit_linked_and_tables_served() -> None:
    pipe = AnalyticsPipeline(
        staff_names={"ST-001": "Ahmed", "ST-002": "Omar"},
        table_assignments={"ST-001": ["1"], "ST-002": ["2"]},
    )
    t0 = 1_700_000_000.0

    # Seat guests at Table 01 (t0 .. t0+15) so session_id=1 opens with occupied_at = t0
    for dt in range(0, 16):
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, table_occ={"1": (101, 102)}))
    sess1 = pipe.table_stay.get_active_session("1")
    assert sess1 is not None

    # Fast walk-by past Table 01 for 5 seconds at 0.85 m/s (> 0.45 m/s) -> must NOT count as a visit!
    for i, dt in enumerate(range(20, 26)):
        wx = 4.6 + i * 0.85
        st = MappedStaff("ST-001", 1, "51", wx, 2.0, wx / 8.0, 0.67)
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, staff=[st], table_occ={"1": (101, 102)}))
    pipe.process_mapped_scene(_mapped_frame(t0 + 27, staff=[MappedStaff("ST-001", 1, "51", 0.5, 0.5, 0.06, 0.9)], table_occ={"1": (101, 102)}))
    assert len(pipe.service_detection.get_all_visits()) == 0

    # Real stopped service at Table 01 from t0+40 to t0+46 (6 s >= 4 s, speed=0) -> confirmed first contact (L_fc = 40 s <= 120 s)
    visit_events = []
    for dt in range(40, 47):
        st = MappedStaff("ST-001", 1, "51", 5.8, 2.0, 0.72, 0.67)  # 0.25 m from T1 edge <= 0.75 m
        res = pipe.process_mapped_scene(_mapped_frame(t0 + dt, staff=[st], table_occ={"1": (101, 102)}))
        visit_events.extend(res.events)

    # While standing inside Table 01 range -> status shows "At Table 01"!
    assert pipe.build_staff_member_details(as_of=t0 + 46.0)[0].status_label == "At Table 01"
    assert pipe.build_staff_activity_rows(as_of=t0 + 46.0)[0].attendance_status == "At Table 01"

    # Waiter steps away for only 3 s (t0+47..t0+49 <= 5 s) -> visit must stay OPEN, status flips back to "On floor"!
    for dt in (47, 48, 49):
        res_mid = pipe.process_mapped_scene(
            _mapped_frame(t0 + dt, staff=[MappedStaff("ST-001", 1, "51", 0.5, 0.5, 0.06, 0.9)], table_occ={"1": (101, 102)})
        )
        assert not any(e.event_type == AnalyticsEventType.VISIT_ENDED for e in res_mid.events)
    assert pipe.build_staff_member_details(as_of=t0 + 49.0)[0].status_label == "On floor"
    assert pipe.build_staff_activity_rows(as_of=t0 + 49.0)[0].attendance_status == "On floor"

    # Waiter stays away > 5 s (t0+52 = 6 s after last_in_range t0+46) -> closes visit!
    res_end = pipe.process_mapped_scene(
        _mapped_frame(t0 + 52, staff=[MappedStaff("ST-001", 1, "51", 0.5, 0.5, 0.06, 0.9)], table_occ={"1": (101, 102)})
    )
    visit_events.extend(res_end.events)

    assert any(e.event_type == AnalyticsEventType.VISIT_STARTED for e in visit_events)
    assert any(e.event_type == AnalyticsEventType.VISIT_ENDED for e in visit_events)
    assert sess1.first_contact_sec == 40

    stats = pipe.service_detection.compute_stats("ST-001")
    assert stats.total_visits == 1
    assert stats.occupied_table_visits == 1
    assert stats.first_contact_compliance_pct == pytest.approx(100.0)
    assert stats.mean_first_contact_sec == pytest.approx(40.0)

    # Also test empty table visit (Table 02 is empty, stopped 5 s >= 4 s) -> session_id is None
    for dt in range(60, 66):
        st = MappedStaff("ST-001", 1, "51", 2.2, 2.6, 0.27, 0.56)  # 0.25 m from T2 edge <= 0.75 m
        pipe.process_mapped_scene(_mapped_frame(t0 + dt, staff=[st], table_occ={"1": (101, 102)}))
    pipe.process_mapped_scene(_mapped_frame(t0 + 72, staff=[MappedStaff("ST-001", 1, "51", 0.5, 0.5, 0.06, 0.9)], table_occ={"1": (101, 102)}))

    # KPI #6: Distinct tables served & assigned vs empty visits
    tbl_summ = pipe.staff_tables.get_staff_summary("ST-001")
    assert tbl_summ.total_service_visits == 2
    assert tbl_summ.occupied_table_visits == 1
    assert tbl_summ.empty_table_visits == 1
    assert tbl_summ.distinct_tables_served == ("1",)
    assert tbl_summ.assigned_visits_count == 1


# ---------------------------------------------------------------------------
# KPI #3 (Unique Customers) + KPI #5 (Attendance) + Attention Alerts
# ---------------------------------------------------------------------------


def test_kpi3_kpi5_and_ui_adapters_end_to_end() -> None:
    pipe = AnalyticsPipeline(
        staff_names={"ST-001": "Youssef"},
        table_assignments={"ST-001": ["1", "2"]},
    )
    t0 = 1_700_000_000.0

    # 2 seated customers at T1 + 1 unseated customer near entrance + ST-001 on floor for 190 s (> 3 min, no visit -> alert!)
    for dt in range(0, 191, 2):
        c1 = MappedCustomer(101, "51", 5.45, 3.0, 0.68, 0.5)
        c2 = MappedCustomer(102, "51", 6.15, 3.0, 0.77, 0.5)
        c_walk = MappedCustomer(999, "51", 0.5, 0.5, 0.06, 0.9)
        st = MappedStaff("ST-001", 1, "51", 1.0, 1.0, 0.12, 0.83)
        pipe.process_mapped_scene(
            _mapped_frame(t0 + dt, staff=[st], customers=[c1, c2, c_walk], table_occ={"1": (101, 102)})
        )
        if dt == 120:
            # At 2 minutes (< 3 min threshold) -> NO alert yet!
            assert len(pipe.build_attention_alerts(as_of=t0 + 120.0)) == 0

    # KPI #3: 2 seated + 1 unseated = 3 live customers, 2 unique seated visits (immune to track ID resets!)
    assert pipe.unique_customers.get_customers_now("51") == 3
    summary = pipe.get_kpi_summary(as_of=t0 + 190.0)
    assert summary["kpi3_unique_customer_visits"] == 2

    # KPI #5: Attendance & shift hours
    att = pipe.staff_attendance.get_record("ST-001")
    assert att is not None
    assert att.on_floor is True
    assert att.total_worked_sec == pytest.approx(190.0)
    assert pipe.staff_attendance.get_staff_on_floor_count() == 1

    # Needs Attention alert because T1 waited 190 s (> 180 s = 3 min) with zero waiter contact
    alerts = pipe.build_attention_alerts(as_of=t0 + 190.0)
    assert len(alerts) == 1
    assert alerts[0].target_id == 1

    # UI Adapters align cleanly with ui/data_models.py
    t_states = pipe.build_table_states(as_of=t0 + 190.0)
    assert t_states[0].status == TableStatus.NEEDS_ATTENTION
    assert t_states[0].guests == 2
    assert len(pipe.build_table_analytics_rows(as_of=t0 + 190.0)) == 2
    assert len(pipe.build_staff_activity_rows(as_of=t0 + 190.0)) == 1
    assert len(pipe.build_staff_member_details(as_of=t0 + 190.0)) == 1


# ---------------------------------------------------------------------------
# End-to-End Integration with Real 3D SimpleStreamGenerator + SceneMapper
# ---------------------------------------------------------------------------


def test_scene_mapper_and_pipeline_with_simple_stream_generator_person_only() -> None:
    gen = SimpleStreamGenerator()
    cam = gen.camera
    floor_pts = [
        list(cam.project_point(0, 6, 0)),
        list(cam.project_point(8, 6, 0)),
        list(cam.project_point(8, 0, 0)),
        list(cam.project_point(0, 0, 0)),
    ]
    tables = [
        _make_table("1", "Table 01", 5.8, 2.7),
        _make_table("2", "Table 02", 2.2, 3.3),
    ]
    mapper = SceneMapper()
    mapper.register_zone("51", "Main Hall", tables=tables, camera_points=floor_pts, floor_width_m=8.0, floor_height_m=6.0)
    pipe = AnalyticsPipeline(scene_mapper=mapper)

    # Simulate 15 seconds of person-only scenes (matching Amr's OSNet branch where Scene.get_tables() == []!)
    base_ts = 1_700_000_000.0
    for step_idx in range(0, 16):
        raw_scene = gen._build_scene(base_ts + step_idx)
        person_only_scene = Scene(
            zone_id=raw_scene.get_zone_id(),
            timestamp=raw_scene.get_timestamp(),
            detected_objects=raw_scene.get_persons(),  # ZERO VTables!
        )
        pipe.process_scene(person_only_scene, smooth=False)

    # Table 01 (2 customers) and Table 02 (1 customer) both confirmed purely from 2D floor geometry!
    s1 = pipe.table_stay.get_active_session("1")
    s2 = pipe.table_stay.get_active_session("2")
    assert s1 is not None and s1.party_size == 2
    assert s2 is not None and s2.party_size == 1
    assert pipe.staff_attendance.get_staff_on_floor_count() == 2
