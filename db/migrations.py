"""Idempotent schema migrations and startup crash recovery for PostgreSQL (APP-04).

Responsibility:
    Applies the authoritative CrewVision DDL files (`001_config_schema.sql` then
    `002_silver_schema.sql`) in strict dependency order and seals orphaned open
    Silver interval rows left behind by an abrupt crash or power loss (`NFR-R2`).

External Contracts:
    - Expects `db/sql/001_config_schema.sql` and `db/sql/002_silver_schema.sql`
      to be verbatim copies of the finalized Medallion DDLs.
    - Called once per writer connection initialization before accepting live
      Silver events.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Directory holding verbatim, idempotent PostgreSQL DDL files mounted by Docker and Python.
SQL_DIR = Path(__file__).resolve().parent / "sql"
# Strict DAG execution order: `config.*` FK targets MUST exist before `silver.*`.
MIGRATION_FILES: tuple[str, ...] = (
    "001_config_schema.sql",
    "002_silver_schema.sql",
)


def apply_migrations(conn: Any) -> list[str]:
    """Execute `MIGRATION_FILES` in order inside one transaction and commit.

    Both SQL files use `IF NOT EXISTS` and `ON CONFLICT DO NOTHING`, so running
    this on an already-initialized database is safe and idempotent.

    Returns:
        List of migration filenames executed during this call.
    """
    applied: list[str] = []
    with conn.cursor() as cur:
        for filename in MIGRATION_FILES:
            sql_path = SQL_DIR / filename
            if not sql_path.is_file():
                raise FileNotFoundError(f"Missing SQL migration file: {sql_path}")
            sql_text = sql_path.read_text(encoding="utf-8")
            cur.execute(sql_text)
            applied.append(filename)
    conn.commit()
    return applied


def run_startup_crash_recovery(
    conn: Any,
    now_utc: datetime | None = None,
) -> dict[str, int]:
    """Seal orphaned open rows left by a previous crash or power cut (SRS NFR-R2).

    PostgreSQL exclusion constraints forbid more than one open `[start, )` row
    per entity. Closing orphaned rows at startup lets a fresh `AnalyticsPipeline`
    session begin cleanly while preserving last-confirmed frame watermarks.

    Args:
        conn: Open `psycopg` connection.
        now_utc: Reference UTC timestamp (defaults to current UTC clock; injected
            by deterministic tests).

    Returns:
        Mapping of Silver table name to number of rows sealed.
    """
    ref_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)

    sealed: dict[str, int] = {}
    with conn.cursor() as cur:
        # 1. Table sessions: anchor end bound to last confirmed live frame (`session_last_seen_at`).
        #    Adding +1 us when equal prevents empty half-open `[t, t)` range CheckViolations.
        cur.execute(
            """
            UPDATE silver.table_sessions
               SET session_period = tstzrange(
                       lower(session_period),
                       GREATEST(
                           session_last_seen_at,
                           lower(session_period) + interval '1 microsecond'
                       ),
                       '[)'
                   ),
                   closed_during_outage = TRUE
             WHERE upper_inf(session_period)
            """
        )
        sealed["table_sessions"] = max(0, cur.rowcount or 0)

        # 2. Staff states: seal orphaned active/idle/break episodes at last confirmed live frame.
        cur.execute(
            """
            UPDATE silver.staff_states
               SET episode_period = tstzrange(
                       lower(episode_period),
                       GREATEST(
                           episode_last_seen_at,
                           lower(episode_period) + interval '1 microsecond'
                       ),
                       '[)'
                   )
             WHERE upper_inf(episode_period)
            """
        )
        sealed["staff_states"] = max(0, cur.rowcount or 0)

        # 3. Service visits: no separate `*_last_seen_at` column exists on `silver.service_visits`.
        #    Cap recovery duration to 4 seconds (and never past `ref_now`) so a crash never turns
        #    a brief waiter check-in into an artificial multi-hour table visit.
        cur.execute(
            """
            UPDATE silver.service_visits
               SET visit_period = tstzrange(
                       lower(visit_period),
                       GREATEST(
                           lower(visit_period) + interval '1 microsecond',
                           LEAST(%s, lower(visit_period) + interval '4 seconds')
                       ),
                       '[)'
                   )
             WHERE upper_inf(visit_period)
            """,
            (ref_now,),
        )
        sealed["service_visits"] = max(0, cur.rowcount or 0)

        # 4. Camera gaps: close open hardware outages at startup recovery timestamp.
        cur.execute(
            """
            UPDATE silver.camera_gaps
               SET gap_period = tstzrange(
                       lower(gap_period),
                       GREATEST(%s, lower(gap_period) + interval '1 microsecond'),
                       '[)'
                   )
             WHERE upper_inf(gap_period)
            """,
            (ref_now,),
        )
        sealed["camera_gaps"] = max(0, cur.rowcount or 0)

        # 5. Hourly staff walking distance: close only PAST hour buckets so a mid-hour restart
        #    keeps adding walked meters into the current hour via additive UPSERT.
        cur.execute(
            """
            UPDATE silver.staff_distance_walked
               SET movement_is_closed = TRUE
             WHERE movement_is_closed = FALSE
               AND hour_bucket_start < date_trunc('hour', %s)
            """,
            (ref_now,),
        )
        sealed["staff_distance_walked"] = max(0, cur.rowcount or 0)

    conn.commit()
    return sealed
