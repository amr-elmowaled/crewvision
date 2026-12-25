"""Unit and optional live-PostgreSQL tests for the Silver-layer DB hookup (APP-04).

Covers:
    - Credential-safe `.env` config loading and DSN redaction (`SRS NFR-S3`).
    - `vision/config.json` -> `config.*` synchronization, `camera_region` derivation,
      credential exclusion, and soft-disable of retired tables (`ON DELETE RESTRICT`).
    - Full `AnalyticsPipeline` -> `SilverEventPersistence` translation across all 12
      canonical event types into the 5 finalized `silver.*` tables verbatim.
    - Half-open `[start, end)` `+1 us` empty-range guard, `off_camera -> NULL` zone,
      `local -> DB BIGSERIAL` ID mapping, and mid-hour restart additive distances (`NFR-R2`).
    - Writer batch rollback state restoration, bounded re-queueing on outages, and
      per-event `SAVEPOINT` isolation for malformed payloads.
    - `CrewVisionMainWindow` Simulator-vs-Live persistence isolation (`cv_engine` only).
    - Optional live PostgreSQL 16 integration test (skipped cleanly when DB is unreachable).
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

import psycopg
import pytest

from analytics import (
    AnalyticsEventType,
    AnalyticsPipeline,
    MappedCustomer,
    MappedScene,
    MappedStaff,
    MappedTableSnapshot,
)
from db import (
    DatabaseSettings,
    SilverEventPersistence,
    SilverEventWriter,
    apply_migrations,
    load_database_settings,
    masked_dsn,
    run_startup_crash_recovery,
    sync_vision_config,
)
from db.config_sync import _derive_camera_region

REPO_ROOT = Path(__file__).resolve().parents[1]
VISION_CONFIG_PATH = REPO_ROOT / "vision" / "config.json"


# ---------------------------------------------------------------------------
# Lightweight Fake Cursor / Connection Helpers (Deterministic Unit Tests)
# ---------------------------------------------------------------------------


class _FakeCursor:
    """In-memory DB cursor recording SQL calls and simulating `RETURNING` sequences."""

    def __init__(self, conn: _FakeConnection) -> None:
        self._conn = conn
        self.rowcount = 1
        self._next_fetchone: tuple[Any, ...] | None = None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        normalized = " ".join(sql.split())
        if self._conn.fail_on_substring and self._conn.fail_on_substring in normalized:
            err = self._conn.fail_exc or psycopg.OperationalError("simulated disconnect")
            self._conn.fail_on_substring = None
            raise err
        self._conn.executed.append((normalized, params))
        if "RETURNING session_id" in normalized:
            self._conn.seq["session"] += 1
            self._next_fetchone = (self._conn.seq["session"],)
        elif "RETURNING visit_id" in normalized:
            self._conn.seq["visit"] += 1
            self._next_fetchone = (self._conn.seq["visit"],)
        elif "RETURNING episode_id" in normalized:
            self._conn.seq["episode"] += 1
            self._next_fetchone = (self._conn.seq["episode"],)
        else:
            self._next_fetchone = None

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._next_fetchone


class _FakeConnection:
    """In-memory DB connection tracking commits, rollbacks, closes, and SQL calls."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.commits = 0
        self.rollbacks = 0
        self.closed = False
        self.seq = {"session": 100, "visit": 200, "episode": 300}
        self.fail_on_substring: str | None = None
        self.fail_exc: Exception | None = None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        self.closed = True


def _mapped_scene(
    ts: float,
    zone_id: str = "51",
    zone_name: str = "Main Hall",
    staff: tuple[MappedStaff, ...] = (),
    customers: tuple[MappedCustomer, ...] = (),
    occ_ids: tuple[int, ...] = (),
    table_id: str = "1",
    label: str = "Table 01",
) -> MappedScene:
    """Build a minimal calibrated `MappedScene` for deterministic pipeline tests."""
    poly = ((1.0, 2.0), (2.5, 2.0), (2.5, 3.0), (1.0, 3.0))
    return MappedScene(
        zone_id=zone_id,
        zone_name=zone_name,
        timestamp=ts,
        staff=staff,
        customers=customers,
        tables=(
            MappedTableSnapshot(
                table_id=table_id,
                zone_id=zone_id,
                label=label,
                x_m=1.75,
                y_m=2.5,
                norm_x=0.25,
                norm_y=0.5,
                seats=4,
                occupant_track_ids=occ_ids,
                floor_polygon_m=poly,
            ),
        ),
    )


def _table_pg_available(dsn: str) -> tuple[bool, str]:
    """Return `(reachable, reason)` for the optional live PostgreSQL integration test."""
    try:
        with psycopg.connect(dsn, connect_timeout=1) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True, ""
    except Exception as exc:
        return False, f"PostgreSQL unreachable at {masked_dsn(dsn)}: {type(exc).__name__}"


# ---------------------------------------------------------------------------
# Unit Tests (Always Run — Zero External PostgreSQL Required)
# ---------------------------------------------------------------------------


def test_dotenv_loading_env_precedence_and_dsn_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario (`NFR-S3`): `.env` supplies defaults, `os.environ` overrides, and passwords stay masked."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# local dev config",
                "CREWVISION_DB_ENABLED=true",
                'POSTGRES_USER="cv_user"',
                "POSTGRES_PASSWORD='secret_value'",
                "POSTGRES_DB=cv_test",
                "POSTGRES_PORT=5544",
                "CREWVISION_DB_BATCH_SIZE=25",
            ]
        ),
        encoding="utf-8",
    )
    for key in (
        "CREWVISION_DB_ENABLED",
        "CREWVISION_DB_ALLOW_SIMULATOR",
        "CREWVISION_DB_DSN",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DB",
        "POSTGRES_PORT",
        "CREWVISION_DB_BATCH_SIZE",
    ):
        monkeypatch.delenv(key, raising=False)

    loaded = load_database_settings(env_path=env_file)
    assert loaded.enabled is True
    assert loaded.allow_simulator is False
    assert loaded.batch_size == 25
    assert "cv_user:secret_value@localhost:5544/cv_test" in loaded.dsn
    assert "secret_value" not in masked_dsn(loaded.dsn)
    assert "***" in masked_dsn(loaded.dsn)

    # Process environment must beat `.env` so CI/tests can flip flags without editing files.
    monkeypatch.setenv("CREWVISION_DB_ENABLED", "false")
    monkeypatch.setenv("CREWVISION_DB_ALLOW_SIMULATOR", "true")
    monkeypatch.setenv("CREWVISION_DB_DSN", "postgresql://admin:topsecret@db.lan:5432/prod")
    overridden = load_database_settings(env_path=env_file)
    assert overridden.enabled is False
    assert overridden.allow_simulator is True
    assert overridden.dsn == "postgresql://admin:topsecret@db.lan:5432/prod"
    assert "topsecret" not in masked_dsn(overridden.dsn)
    # Also ensure libpq keyword conninfo passwords are redacted.
    assert "pw123" not in masked_dsn("host=localhost user=cv password=pw123 dbname=crewvision")


def test_config_sync_derives_camera_region_excludes_credentials_and_soft_disables(tmp_path: Path) -> None:
    """Scenario (`NFR-S3` & `ON DELETE RESTRICT`): sync derives bbox, drops passwords, and soft-disables removed tables."""
    cfg_path = tmp_path / "config.json"
    cfg_data = {
        "username": "admin",
        "password": "SUPER_SECRET_RTSP_PASSWORD",
        "target_fps": 5.0,
        "zones": [
            {
                "zone_id": 51,
                "zone_name": "Main Hall",
                "camera_ip": "192.168.1.100",
                "camera_port": 554,
                "stream": "stream1",
                "calibration": {
                    "camera_points": [[0, 0], [800, 0], [800, 450], [0, 450]],
                    "floor_width_m": 8.0,
                    "floor_height_m": 6.0,
                },
                "tables": [
                    {
                        "table_id": 1,
                        "label": "Table 01",
                        "camera_points": [[100.0, 200.0], [180.0, 205.0], [185.0, 260.0], [95.0, 255.0]],
                    }
                ],
            }
        ],
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    # Verify helper handles both 4-corner UI tables and legacy `region` payloads.
    assert _derive_camera_region(cfg_data["zones"][0]["tables"][0]) == [95.0, 200.0, 90.0, 60.0]
    assert _derive_camera_region({"region": [10, 20, 30, 40]}) == [10.0, 20.0, 30.0, 40.0]
    assert _derive_camera_region({}) == [0.0, 0.0, 1.0, 1.0]

    conn = _FakeConnection()
    counts = sync_vision_config(conn, cfg_path)
    assert counts["floor_zones"] == 1
    assert counts["cameras"] == 1
    assert counts["tables_upserted"] == 1
    assert conn.commits == 1

    # Assert plaintext RTSP password never enters any SQL parameter bundle.
    assert all("SUPER_SECRET_RTSP_PASSWORD" not in repr(params) for _, params in conn.executed)
    # Assert removed tables are soft-disabled via UPDATE (never DELETE).
    assert any("UPDATE config.tables SET is_active = FALSE" in sql for sql, _ in conn.executed)
    assert not any("DELETE FROM config.tables" in sql for sql, _ in conn.executed)


def test_silver_persistence_handles_all_12_event_types_and_guards() -> None:
    """Scenario (`APP-04` / `NFR-R3`): all 12 event types map cleanly to the 5-table schema with guards."""
    conn = _FakeConnection()
    persistence = SilverEventPersistence()
    base_ts = 1_735_000_000.0

    # Drive real AnalyticsPipeline emissions so payload shapes match production bc64665 verbatim.
    pipe = AnalyticsPipeline()
    emitted: list[dict[str, Any]] = []
    # 1. Customers sit at t=0..16s (session opens at t=10s past tau_deb_sec=10s);
    #    staff greets at t=11..16s (visit confirms at t=15s past tau_contact_sec=4s)
    #    so the service visit links to the active table session (`DB session_id = 101`).
    for step in range(0, 17):
        t = base_ts + float(step)
        staff_obs = (MappedStaff("ST-001", 99, "51", 1.75, 1.7, 0.25, 0.5),) if step >= 11 else ()
        res = pipe.process_mapped_scene(
            _mapped_scene(
                ts=t,
                staff=staff_obs,
                customers=(MappedCustomer(10, "51", 1.75, 2.5, 0.25, 0.5),),
                occ_ids=(10,),
            )
        )
        emitted.extend(ev.to_dict() for ev in res.events)

    # 2. Trigger camera outage gap (> 5 s), then close session and visit cleanly.
    res_gap = pipe.process_mapped_scene(_mapped_scene(ts=base_ts + 25.0, staff=(), customers=(), occ_ids=()))
    emitted.extend(ev.to_dict() for ev in res_gap.events)
    for step in range(26, 40):
        res = pipe.process_mapped_scene(_mapped_scene(ts=base_ts + float(step), staff=(), customers=(), occ_ids=()))
        emitted.extend(ev.to_dict() for ev in res.events)

    # Also test synthetic events covering off_camera NULL zone, instant +1us close, and distance close.
    synthetic_events = [
        {
            "event_type": AnalyticsEventType.STAFF_STATE_STARTED.value,
            "timestamp": base_ts + 350.0,
            "zone_id": "51",
            "payload": {
                "episode_id": 999,
                "staff_id": "ST-001",
                "zone_id": "51",
                "activity_state": "break",
                "state_reason": "off_camera",
                "started_at": base_ts + 350.0,
                "last_seen_at": base_ts + 350.0,
                "outage_sec": 0.0,
            },
        },
        {
            "event_type": AnalyticsEventType.STAFF_STATE_ENDED.value,
            "timestamp": base_ts + 350.0,
            "zone_id": "51",
            "payload": {
                "episode_id": 999,
                "staff_id": "ST-001",
                "zone_id": "51",
                "activity_state": "break",
                "state_reason": "off_camera",
                "started_at": base_ts + 350.0,
                "last_seen_at": base_ts + 350.0,  # Zero-length close tests +1 us guard.
                "outage_sec": 5.0,
            },
        },
        {
            "event_type": AnalyticsEventType.STAFF_DISTANCE_UPDATED.value,
            "timestamp": base_ts + 60.0,
            "zone_id": "51",
            "payload": {
                "staff_id": "ST-001",
                "hour_bucket_start": base_ts,
                "distance_m": 12.5,
                "last_seen_at": base_ts + 60.0,
                "is_closed": False,
            },
        },
        {
            "event_type": AnalyticsEventType.STAFF_DISTANCE_CLOSED.value,
            "timestamp": base_ts + 120.0,
            "zone_id": "51",
            "payload": {
                "staff_id": "ST-001",
                "hour_bucket_start": base_ts,
                "distance_m": 20.0,
                "last_seen_at": base_ts + 120.0,
                "is_closed": True,
            },
        },
    ]

    persisted_types: set[str] = set()
    skipped_types: set[str] = set()
    with conn.cursor() as cur:
        for ev in emitted + synthetic_events:
            wrote = persistence.persist_event(cur, ev)
            if wrote:
                persisted_types.add(ev["event_type"])
            else:
                skipped_types.add(ev["event_type"])

    # Events outside the 5-table finalized schema must be explicitly skipped.
    assert "staff_attendance_updated" in skipped_types
    assert "customer_count_changed" in skipped_types
    assert "staff_attendance_updated" not in persisted_types
    assert "customer_count_changed" not in persisted_types

    # Core Silver event types produced by the scenario must persist cleanly.
    assert {"camera_gap_recorded", "session_opened", "session_closed", "visit_started", "visit_ended"}.issubset(
        persisted_types
    )
    assert {"staff_state_started", "staff_state_ended", "staff_distance_updated", "staff_distance_closed"}.issubset(
        persisted_types
    )

    # Verify `service_visits` received the translated DB session_id (101), not local (1).
    visit_inserts = [p for sql, p in conn.executed if "INSERT INTO silver.service_visits" in sql]
    assert visit_inserts and visit_inserts[0][3] == 101

    # Verify `off_camera` break stored `floor_zone_id = None` and zero-length close bumped +1 us.
    off_cam_insert = [
        p
        for sql, p in conn.executed
        if "INSERT INTO silver.staff_states" in sql and p[2] == "off_camera"
    ]
    assert off_cam_insert and off_cam_insert[0][3] is None
    off_cam_close = [
        p
        for sql, p in conn.executed
        if "UPDATE silver.staff_states" in sql and p[0] == datetime.fromtimestamp(base_ts + 350.0, tz=timezone.utc) + timedelta(microseconds=1)
    ]
    assert off_cam_close

    # Verify additive distance deltas: 12.5 first, then +7.5 (not 20.0 overwriting 12.5!).
    dist_upserts = [p for sql, p in conn.executed if "INSERT INTO silver.staff_distance_walked" in sql]
    assert [round(p[2], 3) for p in dist_upserts] == [12.5, 7.5]


def test_writer_rollback_requeues_batch_and_isolates_bad_events() -> None:
    """Scenario (`NFR-R2`): connection drops re-queue events & restore maps; bad payloads isolate via SAVEPOINT."""
    queue: deque[dict[str, Any]] = deque(maxlen=4)
    ev_open = {
        "event_type": "session_opened",
        "timestamp": 1_735_000_010.0,
        "zone_id": "51",
        "payload": {"session_id": 1, "table_id": "1", "occupied_at": 1_735_000_000.0, "party_size": 2},
    }
    ev_bad = {
        "event_type": "staff_state_started",
        "timestamp": 1_735_000_012.0,
        "zone_id": "51",
        "payload": {"episode_id": 1, "staff_id": "ST-001", "activity_state": "invalid_state"},
    }
    ev_gap = {
        "event_type": "camera_gap_recorded",
        "timestamp": 1_735_000_020.0,
        "zone_id": "51",
        "payload": {"gap_id": 1, "gap_start": 1_735_000_012.0, "gap_end": 1_735_000_020.0},
    }

    fake_conn = _FakeConnection()
    writer = SilverEventWriter(
        settings=DatabaseSettings(enabled=True, dsn="postgresql://u:p@localhost/db", batch_size=10),
        event_queue=queue,
        connect_fn=lambda dsn, connect_timeout=3: fake_conn,
    )
    writer._conn = fake_conn
    writer._initialized = True

    # 1. Simulate mid-batch OperationalError -> rollback, restore maps, and re-queue events.
    fake_conn.fail_on_substring = "INSERT INTO silver.table_sessions"
    fake_conn.fail_exc = psycopg.OperationalError("LAN unplugged")
    ok = writer._flush_batch([ev_open, ev_gap])
    assert ok is False
    assert fake_conn.rollbacks == 1
    assert list(queue) == [ev_open, ev_gap]
    assert writer._persistence._session_id_map == {}

    # 2. Re-attach connection and flush batch containing one bad payload -> good events still commit.
    fake_conn2 = _FakeConnection()
    writer._conn = fake_conn2
    ok_isolated = writer._flush_batch([ev_open, ev_bad, ev_gap])
    assert ok_isolated is True
    stats = writer.stats()
    assert stats["persisted_events"] == 2
    assert stats["failed_events"] == 1
    assert any("SAVEPOINT cv_ev_" in sql for sql, _ in fake_conn2.executed)


def test_main_window_simulator_never_enqueues_to_silver_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario (`APP-04` isolation): `simple_generator` never pushes to `silver_event_queue`; `cv_engine` does."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("CREWVISION_DB_ENABLED", "false")

    from PyQt6.QtWidgets import QApplication
    from ui.main_window import CrewVisionMainWindow
    from vision.vision_objects import Scene, VPerson, VStaff

    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = CrewVisionMainWindow()
    try:
        assert win.db_writer is None
        win._on_pipeline_source_changed("simple_generator")
        # Build a valid Scene carrying a staff member so state events fire immediately.
        sim_scene = Scene(
            zone_id=51,
            timestamp=1_735_000_000.0,
            detected_objects=[VStaff(coordinates=[200, 200], dimensions=[40, 80], track_id=1, staff_id="ST-SIM")],
        )
        win._on_scene_from_source("simple_generator", sim_scene)
        assert len(win.silver_event_queue) == 0

        # Switching to Live Stream (`cv_engine`) routes real events straight into `silver_event_queue`.
        win._on_pipeline_source_changed("cv_engine")
        live_scene = Scene(
            zone_id=51,
            timestamp=1_735_000_000.0,
            detected_objects=[
                VStaff(coordinates=[200, 200], dimensions=[40, 80], track_id=2, staff_id="ST-LIVE"),
                VPerson(coordinates=[250, 220], dimensions=[40, 80], track_id=3),
            ],
        )
        win._on_scene_from_source("cv_engine", live_scene)
        assert len(win.silver_event_queue) > 0
        assert all(ev["event_type"] in {e.value for e in AnalyticsEventType} for ev in win.silver_event_queue)
    finally:
        win.close()


# ---------------------------------------------------------------------------
# Live PostgreSQL 16 Integration Test (Skipped Cleanly If DB Is Offline)
# ---------------------------------------------------------------------------


def test_live_postgres_end_to_end_idempotency_and_restart() -> None:
    """Scenario (`APP-04` / `NFR-R2` / `NFR-R3`): end-to-end PostgreSQL round-trip + simulated restart."""
    settings = load_database_settings()
    ok, reason = _table_pg_available(settings.dsn)
    if not ok:
        pytest.skip(reason)

    # Use isolated test identifiers so developer/venue rows in the same DB are never disturbed.
    test_zone = "it-zone-999"
    test_table = "it-table-999"
    test_staff = "IT-STAFF-999"
    now_ts = time.time()
    hour_start = (int(now_ts) // 3600) * 3600.0

    with psycopg.connect(settings.dsn) as conn:
        # 1. Migrations must be idempotent across repeated runs.
        assert apply_migrations(conn) == ["001_config_schema.sql", "002_silver_schema.sql"]
        assert apply_migrations(conn) == ["001_config_schema.sql", "002_silver_schema.sql"]

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_schema, table_name
                  FROM information_schema.tables
                 WHERE table_schema IN ('config', 'silver')
                """
            )
            tables = set(cur.fetchall())

        expected_config = {
            ("config", t)
            for t in (
                "users",
                "floor_zone_info",
                "cameras",
                "tables",
                "staff_info",
                "staff_assignments",
                "system_settings",
                "audit_log",
            )
        }
        expected_silver = {
            ("silver", t)
            for t in (
                "camera_gaps",
                "staff_distance_walked",
                "staff_states",
                "table_sessions",
                "service_visits",
            )
        }
        assert expected_config.issubset(tables)
        assert expected_silver.issubset(tables)

        # 2. Verify real repository `vision/config.json` syncs cleanly without errors.
        if VISION_CONFIG_PATH.is_file():
            sync_result = sync_vision_config(conn, VISION_CONFIG_PATH)
            assert sync_result["cameras"] >= 1

    try:
        # 3. Push a realistic multi-event stream through SilverEventWriter (Run #1).
        queue: deque[dict[str, Any]] = deque(maxlen=500)
        writer = SilverEventWriter(settings=settings, event_queue=queue, config_path=None)
        writer.start()

        pipe1 = AnalyticsPipeline()
        for step in range(0, 15):
            res = pipe1.process_mapped_scene(
                _mapped_scene(
                    ts=hour_start + float(step),
                    zone_id=test_zone,
                    zone_name="Integration Hall",
                    staff=(MappedStaff(test_staff, 7, test_zone, 1.75, 1.7, 0.25, 0.5),),
                    customers=(MappedCustomer(8, test_zone, 1.75, 2.5, 0.25, 0.5),),
                    occ_ids=(8,),
                    table_id=test_table,
                    label="IT Table",
                )
            )
            for ev in res.events:
                queue.append(ev.to_dict())

        # Trigger a camera gap + walk distance update (stays open to test crash recovery!).
        res_gap = pipe1.process_mapped_scene(
            _mapped_scene(
                ts=hour_start + 25.0,
                zone_id=test_zone,
                zone_name="Integration Hall",
                staff=(MappedStaff(test_staff, 7, test_zone, 1.75, 1.7, 0.25, 0.5),),
                customers=(MappedCustomer(8, test_zone, 1.75, 2.5, 0.25, 0.5),),
                occ_ids=(8,),
                table_id=test_table,
                label="IT Table",
            )
        )
        for ev in res_gap.events:
            queue.append(ev.to_dict())

        queue.append(
            {
                "event_type": "staff_distance_updated",
                "timestamp": hour_start + 30.0,
                "zone_id": test_zone,
                "payload": {
                    "staff_id": test_staff,
                    "hour_bucket_start": hour_start,
                    "distance_m": 10.0,
                    "last_seen_at": hour_start + 30.0,
                    "is_closed": False,
                },
            }
        )

        deadline = time.monotonic() + 5.0
        while queue and time.monotonic() < deadline:
            time.sleep(0.05)
        writer.stop(timeout=3.0)
        assert writer.stats()["failed_events"] == 0

        # 4. Simulate crash recovery + fresh app restart (local IDs reset to 1 again!).
        with psycopg.connect(settings.dsn) as conn:
            sealed = run_startup_crash_recovery(
                conn,
                now_utc=datetime.fromtimestamp(hour_start + 60.0, tz=timezone.utc),
            )
            assert sealed["table_sessions"] >= 1
            assert sealed["staff_states"] >= 1
            assert sealed["service_visits"] >= 1

        queue2: deque[dict[str, Any]] = deque(maxlen=500)
        writer2 = SilverEventWriter(settings=settings, event_queue=queue2, config_path=None)
        writer2.start()

        pipe2 = AnalyticsPipeline()
        for step in range(60, 72):
            res = pipe2.process_mapped_scene(
                _mapped_scene(
                    ts=hour_start + float(step),
                    zone_id=test_zone,
                    zone_name="Integration Hall",
                    staff=(MappedStaff(test_staff, 70, test_zone, 1.75, 1.7, 0.25, 0.5),),
                    customers=(MappedCustomer(80, test_zone, 1.75, 2.5, 0.25, 0.5),),
                    occ_ids=(80,),
                    table_id=test_table,
                    label="IT Table",
                )
            )
            for ev in res.events:
                queue2.append(ev.to_dict())
        queue2.append(
            {
                "event_type": "staff_distance_updated",
                "timestamp": hour_start + 75.0,
                "zone_id": test_zone,
                "payload": {
                    "staff_id": test_staff,
                    "hour_bucket_start": hour_start,
                    "distance_m": 5.0,
                    "last_seen_at": hour_start + 75.0,
                    "is_closed": False,
                },
            }
        )
        deadline = time.monotonic() + 5.0
        while queue2 and time.monotonic() < deadline:
            time.sleep(0.05)
        writer2.stop(timeout=3.0)
        assert writer2.stats()["failed_events"] == 0

        # 5. Assert rows landed across ALL 5 Silver tables + auto-upserted `config.staff_info`.
        with psycopg.connect(settings.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM config.staff_info WHERE staff_id = %s", (test_staff,))
                assert cur.fetchone()[0] == 1
                cur.execute("SELECT COUNT(*) FROM silver.camera_gaps WHERE camera_zone_id = %s", (test_zone,))
                assert cur.fetchone()[0] >= 1
                cur.execute("SELECT COUNT(*) FROM silver.table_sessions WHERE table_id = %s", (test_table,))
                assert cur.fetchone()[0] == 2
                cur.execute("SELECT COUNT(*) FROM silver.service_visits WHERE staff_id = %s", (test_staff,))
                assert cur.fetchone()[0] == 2
                cur.execute("SELECT COUNT(*) FROM silver.staff_states WHERE staff_id = %s", (test_staff,))
                assert cur.fetchone()[0] >= 2
                cur.execute(
                    "SELECT distance_m FROM silver.staff_distance_walked WHERE staff_id = %s AND hour_bucket_start = %s",
                    (test_staff, datetime.fromtimestamp(hour_start, tz=timezone.utc)),
                )
                row = cur.fetchone()
                assert row is not None and math_isclose(float(row[0]), 15.0)
    finally:
        # Clean up isolated test entities even when assertions fail.
        with psycopg.connect(settings.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM silver.service_visits WHERE table_id = %s", (test_table,))
                cur.execute("DELETE FROM silver.table_sessions WHERE table_id = %s", (test_table,))
                cur.execute("DELETE FROM silver.camera_gaps WHERE camera_zone_id = %s", (test_zone,))
                cur.execute("DELETE FROM config.staff_info WHERE staff_id = %s", (test_staff,))
                cur.execute("DELETE FROM config.tables WHERE table_id = %s", (test_table,))
                cur.execute("DELETE FROM config.cameras WHERE camera_zone_id = %s", (test_zone,))
                cur.execute("DELETE FROM config.floor_zone_info WHERE floor_zone_id = %s", (test_zone,))
            conn.commit()


def math_isclose(a: float, b: float, tol: float = 1e-3) -> bool:
    """Small tolerance helper verifying PostgreSQL REAL additive distance values."""
    return abs(a - b) <= tol
