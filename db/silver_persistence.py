"""Stateful SQL translator mapping `AnalyticsEvent` envelopes to `silver.*` (APP-04).

Responsibility:
    Translates canonical event dictionaries emitted by `AnalyticsPipeline`
    (`analytics/models.py`) into PostgreSQL SQL statements matching the
    finalized 5-table `db/sql/002_silver_schema.sql` verbatim.

Why Stateful Translation Is Required (Zero Changes to `analytics/`):
    1. `analytics/` resets in-memory ID counters (`_session_seq`, `_visit_seq`,
       `_episode_seq`) to `1` on every restart, whereas PostgreSQL generates
       durable `BIGSERIAL` PKs. This class maps `local_id -> db_id` in RAM.
    2. `silver_schema.sql` enforces half-open `[start, end)` `tstzrange` CHECK
       and `btree_gist` `EXCLUDE` constraints. Any zero-length close
       (`end <= start`) is nudged by `+1 microsecond`, and subsequent intervals
       on the same entity clamp `start >= prev_end` to stay strictly monotonic.
    3. `silver.staff_distance_walked` accumulates walked metres across app
       restarts via per-bucket deltas rather than overwriting with a reset RAM total.

Strict 5-Table Adherence:
    Events without a table in the finalized 5-table `silver_schema.sql`
    (`staff_attendance_updated`, `customer_count_changed`) are intentionally
    skipped and return `False`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Mapping

from db.config_sync import ensure_camera_and_zone, ensure_staff, ensure_table

logger = logging.getLogger(__name__)

# Valid domain enums enforced by CHECK constraints in `002_silver_schema.sql`.
_VALID_ACTIVITY_STATES = frozenset({"active", "idle", "break"})
_VALID_STATE_REASONS = frozenset({"stationary", "on_phone", "break_zone", "off_camera"})
# Events intentionally omitted because finalized `silver_schema.sql` derives them from other tables.
_SKIPPED_EVENT_TYPES = frozenset({"staff_attendance_updated", "customer_count_changed"})
# Minimum non-empty duration for half-open `[start, end)` PostgreSQL `tstzrange` values.
_MIN_RANGE_STEP = timedelta(microseconds=1)


def _to_utc(ts: float | int) -> datetime:
    """Convert a Unix epoch timestamp (seconds) to a timezone-aware UTC `datetime`."""
    return datetime.fromtimestamp(float(ts), tz=timezone.utc)


def _ensure_strictly_after(start_dt: datetime, end_dt: datetime) -> datetime:
    """Ensure `end_dt > start_dt` so half-open `tstzrange(start, end, '[)')` is never empty."""
    if end_dt <= start_dt:
        return start_dt + _MIN_RANGE_STEP
    return end_dt


def _as_int(value: Any, field_name: str) -> int:
    """Parse a non-bool integer ID from an event payload or raise `ValueError`."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} cannot be None or bool")
    return int(value)


def _as_non_empty_str(value: Any, field_name: str) -> str:
    """Normalize a required string identifier from an event payload."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be None or bool")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} cannot be empty")
    return text


class SilverEventPersistence:
    """Translates live `AnalyticsEvent` dicts into the 5 finalized `silver.*` tables.

    Maintains per-process caches for FK existence checks, `local_id -> db_id`
    mappings, monotonic interval watermarks, and additive hourly distance baselines.
    Supports `snapshot_state()` / `restore_state()` so rolled-back transactions
    never leave in-memory caches diverged from PostgreSQL.
    """

    def __init__(self) -> None:
        # Caches preventing redundant `INSERT ... ON CONFLICT DO NOTHING` FK calls per frame.
        self._known_zones: set[str] = set()
        self._known_tables: set[str] = set()
        self._known_staff: set[str] = set()

        # Table sessions (`silver.table_sessions`).
        self._session_id_map: dict[int, int] = {}
        self._session_meta: dict[int, tuple[str, datetime]] = {}
        self._last_session_end_by_table: dict[str, datetime] = {}
        self._open_session_by_table: dict[str, int] = {}

        # Service visits (`silver.service_visits`).
        self._visit_id_map: dict[int, int] = {}
        self._visit_meta: dict[int, tuple[str, str, datetime]] = {}
        self._last_visit_end: dict[tuple[str, str], datetime] = {}
        self._open_visit_by_pair: dict[tuple[str, str], int] = {}

        # Staff activity episodes (`silver.staff_states`).
        self._episode_id_map: dict[int, int] = {}
        self._episode_meta: dict[int, tuple[str, datetime]] = {}
        self._last_episode_end_by_staff: dict[str, datetime] = {}
        self._open_episode_by_staff: dict[str, int] = {}

        # Camera outages (`silver.camera_gaps`).
        self._last_gap_end_by_zone: dict[str, datetime] = {}

        # Last local cumulative distance observed per `(staff_id, hour_bucket_start)`
        # so restart-safe deltas are added to PostgreSQL instead of overwriting prior runs.
        self._hour_bucket_last_local: dict[tuple[str, datetime], float] = {}

    def snapshot_state(self) -> dict[str, Any]:
        """Return a shallow-copied checkpoint of all in-memory maps before a DB transaction."""
        return {
            "known_zones": set(self._known_zones),
            "known_tables": set(self._known_tables),
            "known_staff": set(self._known_staff),
            "session_id_map": dict(self._session_id_map),
            "session_meta": dict(self._session_meta),
            "last_session_end_by_table": dict(self._last_session_end_by_table),
            "open_session_by_table": dict(self._open_session_by_table),
            "visit_id_map": dict(self._visit_id_map),
            "visit_meta": dict(self._visit_meta),
            "last_visit_end": dict(self._last_visit_end),
            "open_visit_by_pair": dict(self._open_visit_by_pair),
            "episode_id_map": dict(self._episode_id_map),
            "episode_meta": dict(self._episode_meta),
            "last_episode_end_by_staff": dict(self._last_episode_end_by_staff),
            "open_episode_by_staff": dict(self._open_episode_by_staff),
            "last_gap_end_by_zone": dict(self._last_gap_end_by_zone),
            "hour_bucket_last_local": dict(self._hour_bucket_last_local),
        }

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restore in-memory maps to `snapshot` after a transaction or savepoint rollback."""
        self._known_zones = set(snapshot["known_zones"])
        self._known_tables = set(snapshot["known_tables"])
        self._known_staff = set(snapshot["known_staff"])
        self._session_id_map = dict(snapshot["session_id_map"])
        self._session_meta = dict(snapshot["session_meta"])
        self._last_session_end_by_table = dict(snapshot["last_session_end_by_table"])
        self._open_session_by_table = dict(snapshot["open_session_by_table"])
        self._visit_id_map = dict(snapshot["visit_id_map"])
        self._visit_meta = dict(snapshot["visit_meta"])
        self._last_visit_end = dict(snapshot["last_visit_end"])
        self._open_visit_by_pair = dict(snapshot["open_visit_by_pair"])
        self._episode_id_map = dict(snapshot["episode_id_map"])
        self._episode_meta = dict(snapshot["episode_meta"])
        self._last_episode_end_by_staff = dict(snapshot["last_episode_end_by_staff"])
        self._open_episode_by_staff = dict(snapshot["open_episode_by_staff"])
        self._last_gap_end_by_zone = dict(snapshot["last_gap_end_by_zone"])
        self._hour_bucket_last_local = dict(snapshot["hour_bucket_last_local"])

    def clear_fk_cache(self) -> None:
        """Clear cached FK existence sets (e.g., after external DB reset or manual edits)."""
        self._known_zones.clear()
        self._known_tables.clear()
        self._known_staff.clear()

    def _ensure_zone_cached(self, cur: Any, zone_id: str) -> None:
        if zone_id in self._known_zones:
            return
        ensure_camera_and_zone(cur, zone_id)
        self._known_zones.add(zone_id)

    def _ensure_table_cached(self, cur: Any, table_id: str, zone_id: str, label: str | None = None) -> None:
        self._ensure_zone_cached(cur, zone_id)
        if table_id in self._known_tables:
            return
        ensure_table(cur, table_id, zone_id, label=label)
        self._known_tables.add(table_id)

    def _ensure_staff_cached(self, cur: Any, staff_id: str) -> None:
        if staff_id in self._known_staff:
            return
        ensure_staff(cur, staff_id)
        self._known_staff.add(staff_id)

    def persist_event(self, cur: Any, event: Mapping[str, Any]) -> bool:
        """Persist one `AnalyticsEvent` envelope dictionary using an open DB cursor.

        Returns:
            `True` when the event wrote to PostgreSQL; `False` when intentionally
            skipped (e.g., events outside the 5-table schema or orphan updates whose
            opening event occurred before the writer attached).
        """
        event_type = _as_non_empty_str(event.get("event_type"), "event_type")
        if event_type in _SKIPPED_EVENT_TYPES:
            logger.debug("Skipping %s (not stored in 5-table silver_schema.sql)", event_type)
            return False

        raw_payload = event.get("payload")
        if not isinstance(raw_payload, Mapping):
            raise ValueError(f"Event {event_type!r} payload must be a mapping")
        payload = raw_payload
        zone_id = _as_non_empty_str(payload.get("zone_id", event.get("zone_id")), "zone_id")
        event_ts = float(event.get("timestamp", 0.0))

        handlers = {
            "camera_gap_recorded": self._handle_camera_gap,
            "session_opened": self._handle_session_opened,
            "session_updated": self._handle_session_updated,
            "session_closed": self._handle_session_closed,
            "visit_started": self._handle_visit_started,
            "visit_ended": self._handle_visit_ended,
            "staff_state_started": self._handle_staff_state_started,
            "staff_state_ended": self._handle_staff_state_ended,
            "staff_distance_updated": self._handle_staff_distance,
            "staff_distance_closed": self._handle_staff_distance,
        }
        handler = handlers.get(event_type)
        if handler is None:
            logger.debug("Skipping unrecognized analytics event_type=%r", event_type)
            return False
        return handler(cur, event_type, event_ts, zone_id, payload)

    def _handle_camera_gap(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Insert a hardware camera outage window into `silver.camera_gaps` (NFR-R3)."""
        self._ensure_zone_cached(cur, zone_id)
        start_dt = _to_utc(payload["gap_start"])
        prev_end = self._last_gap_end_by_zone.get(zone_id)
        # Clamp start against previously recorded outage end to satisfy `excl_camera_gaps_no_overlap`.
        if prev_end is not None and start_dt < prev_end:
            start_dt = prev_end

        raw_end = payload.get("gap_end")
        if raw_end is None:
            cur.execute(
                """
                INSERT INTO silver.camera_gaps (camera_zone_id, gap_period)
                VALUES (%s, tstzrange(%s, NULL, '[)'))
                """,
                (zone_id, start_dt),
            )
            return True

        end_dt = _ensure_strictly_after(start_dt, _to_utc(raw_end))
        cur.execute(
            """
            INSERT INTO silver.camera_gaps (camera_zone_id, gap_period)
            VALUES (%s, tstzrange(%s, %s, '[)'))
            """,
            (zone_id, start_dt, end_dt),
        )
        self._last_gap_end_by_zone[zone_id] = end_dt
        return True

    def _handle_session_opened(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Open a new `silver.table_sessions` sitting and record its `local -> DB` ID."""
        local_id = _as_int(payload.get("session_id"), "session_id")
        table_id = _as_non_empty_str(payload.get("table_id"), "table_id")
        label = str(payload["label"]).strip() if payload.get("label") else None
        self._ensure_table_cached(cur, table_id, zone_id, label=label)

        start_dt = _to_utc(payload.get("occupied_at", event_ts))
        prev_end = self._last_session_end_by_table.get(table_id)
        if prev_end is not None and start_dt < prev_end:
            start_dt = prev_end

        # Defensively seal any still-open session tracked for this table so GiST EXCLUDE never fails.
        existing_db_id = self._open_session_by_table.get(table_id)
        if existing_db_id is not None:
            old_meta = self._session_meta.get(existing_db_id)
            old_start = old_meta[1] if old_meta is not None else start_dt
            close_dt = _ensure_strictly_after(old_start, start_dt)
            cur.execute(
                """
                UPDATE silver.table_sessions
                   SET session_period = tstzrange(lower(session_period), %s, '[)'),
                       session_last_seen_at = GREATEST(session_last_seen_at, %s),
                       closed_during_outage = TRUE
                 WHERE session_id = %s
                   AND upper_inf(session_period)
                """,
                (close_dt, close_dt, existing_db_id),
            )
            start_dt = max(start_dt, close_dt)
            self._last_session_end_by_table[table_id] = close_dt
            self._open_session_by_table.pop(table_id, None)
            self._session_meta.pop(existing_db_id, None)

        party_size = max(1, int(payload.get("party_size", 1)))
        outage_sec = max(0.0, float(payload.get("outage_sec", 0.0)))
        last_seen_dt = max(start_dt, _to_utc(event_ts))

        cur.execute(
            """
            INSERT INTO silver.table_sessions (
                table_id, session_period, session_last_seen_at,
                max_party_size, outage_sec, closed_during_outage
            )
            VALUES (%s, tstzrange(%s, NULL, '[)'), %s, %s, %s, FALSE)
            RETURNING session_id
            """,
            (table_id, start_dt, last_seen_dt, party_size, outage_sec),
        )
        db_id = int(cur.fetchone()[0])
        self._session_id_map[local_id] = db_id
        self._session_meta[db_id] = (table_id, start_dt)
        self._open_session_by_table[table_id] = db_id
        return True

    def _handle_session_updated(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Advance party size, outage seconds, and watermark on an open table session."""
        local_id = _as_int(payload.get("session_id"), "session_id")
        db_id = self._session_id_map.get(local_id)
        if db_id is None:
            logger.debug("Skipping session_updated for unmapped local session_id=%s", local_id)
            return False

        meta = self._session_meta.get(db_id)
        start_dt = meta[1] if meta is not None else _to_utc(payload.get("occupied_at", event_ts))
        last_seen_dt = max(start_dt, _to_utc(event_ts))
        party_size = max(1, int(payload.get("party_size", 1)))
        outage_sec = max(0.0, float(payload.get("outage_sec", 0.0)))

        cur.execute(
            """
            UPDATE silver.table_sessions
               SET session_last_seen_at = GREATEST(session_last_seen_at, %s),
                   max_party_size = GREATEST(max_party_size, %s),
                   outage_sec = GREATEST(outage_sec, %s)
             WHERE session_id = %s
            """,
            (last_seen_dt, party_size, outage_sec, db_id),
        )
        return True

    def _handle_session_closed(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Seal an active `silver.table_sessions` row with a half-open `[occupied_at, freed_at)`."""
        local_id = _as_int(payload.get("session_id"), "session_id")
        db_id = self._session_id_map.get(local_id)
        if db_id is None:
            logger.debug("Skipping session_closed for unmapped local session_id=%s", local_id)
            return False

        table_id, start_dt = self._session_meta[db_id]
        raw_freed = payload.get("freed_at")
        end_dt = _ensure_strictly_after(start_dt, _to_utc(raw_freed if raw_freed is not None else event_ts))
        last_seen_dt = max(end_dt, _to_utc(event_ts))
        party_size = max(1, int(payload.get("party_size", 1)))
        outage_sec = max(0.0, float(payload.get("outage_sec", 0.0)))
        closed_during_outage = bool(payload.get("closed_during_outage", False))

        cur.execute(
            """
            UPDATE silver.table_sessions
               SET session_period = tstzrange(lower(session_period), %s, '[)'),
                   session_last_seen_at = GREATEST(session_last_seen_at, %s),
                   max_party_size = GREATEST(max_party_size, %s),
                   outage_sec = GREATEST(outage_sec, %s),
                   closed_during_outage = %s
             WHERE session_id = %s
            """,
            (end_dt, last_seen_dt, party_size, outage_sec, closed_during_outage, db_id),
        )

        prev_end = self._last_session_end_by_table.get(table_id)
        self._last_session_end_by_table[table_id] = max(prev_end, end_dt) if prev_end else end_dt
        if self._open_session_by_table.get(table_id) == db_id:
            self._open_session_by_table.pop(table_id, None)
        self._session_meta.pop(db_id, None)
        self._session_id_map.pop(local_id, None)
        return True

    def _handle_visit_started(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Open a verified waiter stop in `silver.service_visits` linked to any active DB session."""
        local_id = _as_int(payload.get("visit_id"), "visit_id")
        table_id = _as_non_empty_str(payload.get("table_id"), "table_id")
        staff_id = _as_non_empty_str(payload.get("staff_id"), "staff_id")
        table_label = str(payload["table_label"]).strip() if payload.get("table_label") else None

        self._ensure_staff_cached(cur, staff_id)
        self._ensure_table_cached(cur, table_id, zone_id, label=table_label)

        # Translate optional in-memory session_id -> DB BIGSERIAL session_id (NULL for empty tables).
        raw_session_id = payload.get("session_id")
        db_session_id: int | None = None
        if raw_session_id is not None and not isinstance(raw_session_id, bool):
            db_session_id = self._session_id_map.get(int(raw_session_id))

        pair = (staff_id, table_id)
        start_dt = _to_utc(payload.get("started_at", event_ts))
        prev_end = self._last_visit_end.get(pair)
        if prev_end is not None and start_dt < prev_end:
            start_dt = prev_end

        # Defensively seal any open visit for `(staff_id, table_id)` to satisfy partial GiST EXCLUDE.
        existing_db_id = self._open_visit_by_pair.get(pair)
        if existing_db_id is not None:
            old_meta = self._visit_meta.get(existing_db_id)
            old_start = old_meta[2] if old_meta is not None else start_dt
            close_dt = _ensure_strictly_after(old_start, start_dt)
            cur.execute(
                """
                UPDATE silver.service_visits
                   SET visit_period = tstzrange(lower(visit_period), %s, '[)')
                 WHERE visit_id = %s
                   AND upper_inf(visit_period)
                """,
                (close_dt, existing_db_id),
            )
            start_dt = max(start_dt, close_dt)
            self._last_visit_end[pair] = close_dt
            self._open_visit_by_pair.pop(pair, None)
            self._visit_meta.pop(existing_db_id, None)

        cur.execute(
            """
            INSERT INTO silver.service_visits (visit_period, staff_id, table_id, session_id)
            VALUES (tstzrange(%s, NULL, '[)'), %s, %s, %s)
            RETURNING visit_id
            """,
            (start_dt, staff_id, table_id, db_session_id),
        )
        db_id = int(cur.fetchone()[0])
        self._visit_id_map[local_id] = db_id
        self._visit_meta[db_id] = (staff_id, table_id, start_dt)
        self._open_visit_by_pair[pair] = db_id
        return True

    def _handle_visit_ended(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Close an active `silver.service_visits` row with a half-open `[started_at, ended_at)`."""
        local_id = _as_int(payload.get("visit_id"), "visit_id")
        db_id = self._visit_id_map.get(local_id)
        if db_id is None:
            logger.debug("Skipping visit_ended for unmapped local visit_id=%s", local_id)
            return False

        staff_id, table_id, start_dt = self._visit_meta[db_id]
        raw_end = payload.get("ended_at")
        end_dt = _ensure_strictly_after(start_dt, _to_utc(raw_end if raw_end is not None else event_ts))

        cur.execute(
            """
            UPDATE silver.service_visits
               SET visit_period = tstzrange(lower(visit_period), %s, '[)')
             WHERE visit_id = %s
            """,
            (end_dt, db_id),
        )
        pair = (staff_id, table_id)
        prev_end = self._last_visit_end.get(pair)
        self._last_visit_end[pair] = max(prev_end, end_dt) if prev_end else end_dt
        if self._open_visit_by_pair.get(pair) == db_id:
            self._open_visit_by_pair.pop(pair, None)
        self._visit_meta.pop(db_id, None)
        self._visit_id_map.pop(local_id, None)
        return True

    def _handle_staff_state_started(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Open a `silver.staff_states` episode (mapping `off_camera` breaks to `floor_zone_id=NULL`)."""
        local_id = _as_int(payload.get("episode_id"), "episode_id")
        staff_id = _as_non_empty_str(payload.get("staff_id"), "staff_id")
        activity_state = _as_non_empty_str(payload.get("activity_state"), "activity_state").lower()
        if activity_state not in _VALID_ACTIVITY_STATES:
            raise ValueError(f"Unsupported activity_state: {activity_state!r}")

        raw_reason = payload.get("state_reason")
        state_reason: str | None = str(raw_reason).strip().lower() if raw_reason else None
        if state_reason is not None and state_reason not in _VALID_STATE_REASONS:
            raise ValueError(f"Unsupported state_reason: {state_reason!r}")

        self._ensure_staff_cached(cur, staff_id)
        # Off-camera breaks have no physical floor polygon, matching `silver_schema.sql`.
        if state_reason == "off_camera":
            floor_zone_id: str | None = None
        else:
            self._ensure_zone_cached(cur, zone_id)
            floor_zone_id = zone_id

        start_dt = _to_utc(payload.get("started_at", event_ts))
        prev_end = self._last_episode_end_by_staff.get(staff_id)
        # Prevents overlap when an instant prior episode was nudged forward by +1 microsecond.
        if prev_end is not None and start_dt < prev_end:
            start_dt = prev_end

        existing_db_id = self._open_episode_by_staff.get(staff_id)
        if existing_db_id is not None:
            old_meta = self._episode_meta.get(existing_db_id)
            old_start = old_meta[1] if old_meta is not None else start_dt
            close_dt = _ensure_strictly_after(old_start, start_dt)
            cur.execute(
                """
                UPDATE silver.staff_states
                   SET episode_period = tstzrange(lower(episode_period), %s, '[)'),
                       episode_last_seen_at = GREATEST(episode_last_seen_at, %s)
                 WHERE episode_id = %s
                   AND upper_inf(episode_period)
                """,
                (close_dt, close_dt, existing_db_id),
            )
            start_dt = max(start_dt, close_dt)
            self._last_episode_end_by_staff[staff_id] = close_dt
            self._open_episode_by_staff.pop(staff_id, None)
            self._episode_meta.pop(existing_db_id, None)

        last_seen_dt = max(start_dt, _to_utc(payload.get("last_seen_at", event_ts)))
        outage_sec = max(0.0, float(payload.get("outage_sec", 0.0)))

        cur.execute(
            """
            INSERT INTO silver.staff_states (
                staff_id, activity_state, state_reason, floor_zone_id,
                episode_period, episode_last_seen_at, episode_outage_sec
            )
            VALUES (%s, %s, %s, %s, tstzrange(%s, NULL, '[)'), %s, %s)
            RETURNING episode_id
            """,
            (staff_id, activity_state, state_reason, floor_zone_id, start_dt, last_seen_dt, outage_sec),
        )
        db_id = int(cur.fetchone()[0])
        self._episode_id_map[local_id] = db_id
        self._episode_meta[db_id] = (staff_id, start_dt)
        self._open_episode_by_staff[staff_id] = db_id
        return True

    def _handle_staff_state_ended(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Close an active `silver.staff_states` episode with cached outage seconds."""
        local_id = _as_int(payload.get("episode_id"), "episode_id")
        db_id = self._episode_id_map.get(local_id)
        if db_id is None:
            logger.debug("Skipping staff_state_ended for unmapped local episode_id=%s", local_id)
            return False

        staff_id, start_dt = self._episode_meta[db_id]
        raw_end = payload.get("last_seen_at")
        end_dt = _ensure_strictly_after(start_dt, _to_utc(raw_end if raw_end is not None else event_ts))
        outage_sec = max(0.0, float(payload.get("outage_sec", 0.0)))

        cur.execute(
            """
            UPDATE silver.staff_states
               SET episode_period = tstzrange(lower(episode_period), %s, '[)'),
                   episode_last_seen_at = GREATEST(episode_last_seen_at, %s),
                   episode_outage_sec = GREATEST(episode_outage_sec, %s)
             WHERE episode_id = %s
            """,
            (end_dt, end_dt, outage_sec, db_id),
        )
        prev_end = self._last_episode_end_by_staff.get(staff_id)
        self._last_episode_end_by_staff[staff_id] = max(prev_end, end_dt) if prev_end else end_dt
        if self._open_episode_by_staff.get(staff_id) == db_id:
            self._open_episode_by_staff.pop(staff_id, None)
        self._episode_meta.pop(db_id, None)
        self._episode_id_map.pop(local_id, None)
        return True

    def _handle_staff_distance(
        self,
        cur: Any,
        event_type: str,
        event_ts: float,
        zone_id: str,
        payload: Mapping[str, Any],
    ) -> bool:
        """Additively upsert hourly walking distance into `silver.staff_distance_walked`.

        Because `analytics/` resets cumulative distance to `0.0` on app restart,
        we track per-process deltas and add them (`distance_m + EXCLUDED.distance_m`)
        so a mid-hour restart never erases metres walked earlier in the same hour.
        """
        staff_id = _as_non_empty_str(payload.get("staff_id"), "staff_id")
        self._ensure_staff_cached(cur, staff_id)

        bucket_dt = _to_utc(payload["hour_bucket_start"])
        last_seen_dt = max(bucket_dt, _to_utc(payload.get("last_seen_at", event_ts)))
        new_local_m = max(0.0, float(payload.get("distance_m", 0.0)))
        is_closed = (event_type == "staff_distance_closed") or bool(payload.get("is_closed", False))

        key = (staff_id, bucket_dt)
        prev_local_m = self._hour_bucket_last_local.get(key, 0.0)
        delta_m = max(0.0, new_local_m - prev_local_m)
        self._hour_bucket_last_local[key] = max(prev_local_m, new_local_m)

        cur.execute(
            """
            INSERT INTO silver.staff_distance_walked (
                staff_id, hour_bucket_start, distance_m, movement_last_seen_at, movement_is_closed
            )
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (staff_id, hour_bucket_start) DO UPDATE
                SET distance_m = silver.staff_distance_walked.distance_m + EXCLUDED.distance_m,
                    movement_last_seen_at = GREATEST(
                        silver.staff_distance_walked.movement_last_seen_at,
                        EXCLUDED.movement_last_seen_at
                    ),
                    movement_is_closed = (
                        silver.staff_distance_walked.movement_is_closed
                        OR EXCLUDED.movement_is_closed
                    )
            """,
            (staff_id, bucket_dt, delta_m, last_seen_dt, is_closed),
        )
        return True
