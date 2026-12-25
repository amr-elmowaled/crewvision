-- ============================================================================
-- CrewVision — Silver Layer PostgreSQL DDL (`schema: silver`)
-- ============================================================================
-- Responsibility:
--   Stores cleaned, calibrated, verified restaurant business facts emitted on
--   the hot path by Consumer 2 (Python RAM -> PostgreSQL), minus camera-outage
--   blind windows (NFR-R3), with zero raw images/video (NFR-S2) and zero
--   high-frequency per-frame coordinate telemetry.
--
-- Companion Docs:
--   - schema_unnormalized.md (requirements walkthrough & finalized summary)
--   - ../context.md (Silver layer specification — sync once approved)
--   - ../../config_layer/schema.md (human-managed lookup tables)
--   - ../../quarantine_layer/schema.md (quarantine.unknown_staff_tracks)
--
-- Prerequisites (Execution Order):
--   Create the `config` schema and its referenced tables BEFORE running this
--   migration:
--     1. config.staff_info(staff_id TEXT PK, ...)
--     2. config.floor_zone_info(floor_zone_id TEXT PK, ...)
--        (Note: matches config_layer/schema.md — not `config.floor_zones`)
--     3. config.tables(table_id TEXT PK, ...)      -- still to add to config_layer/schema.md
--     4. config.cameras(camera_zone_id TEXT PK, ...) -- still to add to config_layer/schema.md
--
--   Run table creation in the order below because `silver.service_visits`
--   references `silver.table_sessions(session_id)`.
--
-- Interval Standard (Permanent Across All CrewVision DDLs):
--   Arbitrary time intervals use PostgreSQL `tstzrange` with half-open bounds
--   `[start, end)` when closed and `[start, )` (`upper_inf(col) = TRUE`) while
--   open, paired with `btree_gist` `EXCLUDE USING gist (... WITH =, col WITH &&)`
--   to prevent overlapping rows at the database layer. Half-open bounds allow
--   back-to-back episodes sharing a boundary timestamp (e.g., [13:00, 13:20)
--   and [13:20, 13:45)) without false overlap errors.
--   Crash-recovery watermarks (`*_last_seen_at`) stay separate `TIMESTAMPTZ`
--   columns because an open range `[start, )` has `upper(col) = NULL`.
--
-- Idempotency:
--   Uses `IF NOT EXISTS` on extension, schema, tables, and indexes so re-running
--   the script against an already-initialized database is safe.
-- ============================================================================

-- Required to combine scalar equality (`=`) with `tstzrange` overlap (`&&`)
-- inside the same GiST EXCLUDE constraint.
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE SCHEMA IF NOT EXISTS silver;


-- ============================================================================
-- 1. silver.camera_gaps
-- ============================================================================
-- Purpose:
--   Authoritative log of physical camera stream drops / blind windows (> 5 s)
--   supporting NFR-R3 (outage exclusion across KPIs), FR-11.5 (camera health),
--   and NFR-R2 (mid-outage crash recovery).
-- Retention:
--   Long-term (tiny row count: typically 0-10 rows/day).
-- ============================================================================
CREATE TABLE IF NOT EXISTS silver.camera_gaps (
    gap_id          BIGSERIAL    PRIMARY KEY,
    -- Physical camera stream identifier (e.g., '51', 'cam_main_hall'); outages
    -- belong to hardware camera feeds, never logical floor polygons.
    camera_zone_id  TEXT         NOT NULL,
    -- Half-open outage window `[gap_start, gap_end)` when recovered, or
    -- `[gap_start, )` (`upper_inf(gap_period) = TRUE`) while still offline.
    gap_period      tstzrange    NOT NULL,

    -- Prefer soft-disabling retired cameras in config.cameras to preserve outage history.
    CONSTRAINT fk_camera_gaps_camera
        FOREIGN KEY (camera_zone_id)
        REFERENCES config.cameras (camera_zone_id)
        ON DELETE RESTRICT,

    -- Enforces non-empty, finite lower bound, inclusive `[`, and either open `)`
    -- or exclusive `)` upper bound so back-to-back windows stay non-overlapping.
    CONSTRAINT chk_camera_gaps_period
        CHECK (
            NOT isempty(gap_period)
            AND lower(gap_period) IS NOT NULL
            AND lower_inc(gap_period)
            AND (upper_inf(gap_period) OR NOT upper_inc(gap_period))
        ),

    -- Blocks overlapping outages (and implicitly prevents > 1 open outage) per
    -- physical camera stream; its GiST index also accelerates `&&` overlap checks
    -- against [occupied_at, first_visit_started_at] wait windows (NFR-R3).
    CONSTRAINT excl_camera_gaps_no_overlap
        EXCLUDE USING gist (
            camera_zone_id WITH =,
            gap_period WITH &&
        )
);

-- Tiny partial index for instant startup crash-recovery lookup of open outages (NFR-R2).
CREATE INDEX IF NOT EXISTS idx_open_camera_gaps
    ON silver.camera_gaps (camera_zone_id)
    WHERE upper_inf(gap_period);


-- ============================================================================
-- 2. silver.staff_distance_walked
-- ============================================================================
-- Purpose:
--   Hourly smoothed walking distance (metres) per verified staff member
--   (KPI #1). Daily/weekly totals aggregate via SUM(distance_m) — no separate
--   daily summary row required here.
-- Note on Interval Standard:
--   Deliberately keeps `hour_bucket_start TIMESTAMPTZ` (NOT `tstzrange`)
--   because every row represents a fixed 1-hour clock bucket in the primary
--   key, not an arbitrary start/end event interval.
-- ============================================================================
CREATE TABLE IF NOT EXISTS silver.staff_distance_walked (
    staff_id               TEXT         NOT NULL,
    -- Truncated clock-hour start (e.g., '2026-12-16 13:00:00+02'); encodes both
    -- operating date and hour in a single timezone-aware timestamp.
    hour_bucket_start      TIMESTAMPTZ  NOT NULL,
    -- Accumulated smoothed floor distance walked during this clock hour (metres, >= 0).
    distance_m             REAL         NOT NULL DEFAULT 0,
    -- Latest frame timestamp folded into distance_m so crash recovery resumes cleanly.
    movement_last_seen_at  TIMESTAMPTZ  NOT NULL,
    -- FALSE during the live hour; flips to TRUE once the clock hour seals.
    movement_is_closed     BOOLEAN      NOT NULL DEFAULT FALSE,

    CONSTRAINT pk_staff_distance_walked
        PRIMARY KEY (staff_id, hour_bucket_start),

    -- Right-to-delete (NFR-S4): removing an employee cascades and erases their
    -- personal movement history.
    CONSTRAINT fk_staff_distance_staff
        FOREIGN KEY (staff_id)
        REFERENCES config.staff_info (staff_id)
        ON DELETE CASCADE,

    -- Blocks negative distances from math or smoothing bugs.
    CONSTRAINT chk_staff_distance_non_negative
        CHECK (distance_m >= 0),

    -- Prevents timestamp regressions earlier than the bucket's own start hour.
    CONSTRAINT chk_staff_distance_last_seen
        CHECK (movement_last_seen_at >= hour_bucket_start)
);

-- Keeps startup crash-recovery lookup of the active hour bucket sub-millisecond
-- even as years of closed historical rows accumulate.
CREATE INDEX IF NOT EXISTS idx_open_staff_distance
    ON silver.staff_distance_walked (staff_id, hour_bucket_start)
    WHERE movement_is_closed = FALSE;

-- Speeds up cross-staff daily/hourly dashboard queries because the PK leads
-- with `staff_id`, not `hour_bucket_start`.
CREATE INDEX IF NOT EXISTS idx_staff_distance_hour
    ON silver.staff_distance_walked (hour_bucket_start);


-- ============================================================================
-- 3. silver.staff_states
-- ============================================================================
-- Purpose:
--   Continuous (activity_state, floor_zone_id) episodes per verified staff
--   member (KPI #1 active/idle/break & KPI #5 attendance + StaffPage zone
--   Gantt timeline). Daily attendance derives directly from these episodes
--   before rolling up long-term into gold.staff_daily.
-- Retention:
--   Rolling ~14 days (purge old closed rows after rolling daily totals into
--   gold.staff_daily).
-- ============================================================================
CREATE TABLE IF NOT EXISTS silver.staff_states (
    episode_id            BIGSERIAL    PRIMARY KEY,
    staff_id              TEXT         NOT NULL,
    -- Classified activity state: 'active', 'idle' (< 0.2 m/s >= 30 s), or 'break' (>= 5 min).
    activity_state        TEXT         NOT NULL,
    -- Optional trigger detail: 'stationary' | 'on_phone' (Sem 2 OI-5) |
    -- 'break_zone' | 'off_camera' (OI-6).
    state_reason          TEXT         NULL,
    -- Logical 2D floor polygon ('main_hall', 'service_counter', 'break_room');
    -- NULL when the waiter is off-camera during a break.
    floor_zone_id         TEXT         NULL,
    -- Half-open episode window `[started_at, ended_at)` when closed, or
    -- `[started_at, )` (`upper_inf(episode_period) = TRUE`) while ongoing.
    -- Start bound is backdated past debounce to when the state actually began.
    episode_period        tstzrange    NOT NULL,
    -- Latest confirmed frame timestamp while open (kept separate from
    -- `episode_period` because an open `[start, )` range has `upper = NULL`;
    -- lets crash recovery seal an interrupted episode at its last live frame).
    episode_last_seen_at  TIMESTAMPTZ  NOT NULL,
    -- Cached camera-outage seconds overlapping this episode (NFR-R3). Stored
    -- here instead of splitting the row so a 25 s hiccup during a 20 min break
    -- preserves break_count = 1 and exact longest_break (FR-2.3).
    episode_outage_sec    REAL         NOT NULL DEFAULT 0,

    -- Right-to-delete (NFR-S4): removing an employee erases personal state episodes.
    CONSTRAINT fk_staff_states_staff
        FOREIGN KEY (staff_id)
        REFERENCES config.staff_info (staff_id)
        ON DELETE CASCADE,

    -- Matches config_layer/schema.md table name (`floor_zone_info`).
    -- Prefer soft-disabling retired zones to preserve recent episode history.
    CONSTRAINT fk_staff_states_floor_zone
        FOREIGN KEY (floor_zone_id)
        REFERENCES config.floor_zone_info (floor_zone_id)
        ON DELETE RESTRICT,

    CONSTRAINT chk_staff_states_activity
        CHECK (activity_state IN ('active', 'idle', 'break')),

    CONSTRAINT chk_staff_states_reason
        CHECK (
            state_reason IS NULL
            OR state_reason IN ('stationary', 'on_phone', 'break_zone', 'off_camera')
        ),

    -- Half-open `[start, end)` or open `[start, )`; allows back-to-back state switches.
    CONSTRAINT chk_staff_states_period
        CHECK (
            NOT isempty(episode_period)
            AND lower(episode_period) IS NOT NULL
            AND lower_inc(episode_period)
            AND (upper_inf(episode_period) OR NOT upper_inc(episode_period))
        ),

    CONSTRAINT chk_staff_states_last_seen
        CHECK (episode_last_seen_at >= lower(episode_period)),

    CONSTRAINT chk_staff_states_outage_non_negative
        CHECK (episode_outage_sec >= 0),

    -- Guarantees a waiter cannot simultaneously hold overlapping episodes (e.g.,
    -- both 'active' and 'break') or > 1 open episode; its GiST index also
    -- accelerates per-waiter StaffPage timeline and overlap queries.
    CONSTRAINT excl_staff_states_no_overlap
        EXCLUDE USING gist (
            staff_id WITH =,
            episode_period WITH &&
        )
);

-- Tiny partial index for instant startup crash-recovery lookup of live episodes (NFR-R2).
CREATE INDEX IF NOT EXISTS idx_open_staff_states
    ON silver.staff_states (staff_id)
    WHERE upper_inf(episode_period);

-- Accelerates the rolling 14-day retention purge and Bronze replay window swaps.
CREATE INDEX IF NOT EXISTS idx_staff_states_started_at
    ON silver.staff_states ((lower(episode_period)));


-- ============================================================================
-- 4. silver.table_sessions
-- ============================================================================
-- Purpose:
--   Debounced guest sittings at tables (>= 10 s arrival, >= 10 s empty).
--   Source of truth for KPI #4 (average/median stay duration & table turns)
--   AND KPI #3 (unique seated customer counts & dining-zone crowdedness).
-- Retention:
--   Long-term (compact event table powering historical Analytics & forecasting).
-- ============================================================================
CREATE TABLE IF NOT EXISTS silver.table_sessions (
    session_id            BIGSERIAL    PRIMARY KEY,
    -- Logical table identifier from config.tables (e.g., '51-table-1').
    table_id              TEXT         NOT NULL,
    -- Half-open sitting window `[occupied_at, freed_at)` when closed, or
    -- `[occupied_at, )` (`upper_inf(session_period) = TRUE`) while still live.
    -- Both bounds are backdated past the >= 10 s occupancy/empty debounce.
    session_period        tstzrange    NOT NULL,
    -- Latest confirmed frame timestamp while open (kept separate from
    -- `session_period` because an open `[start, )` range has `upper = NULL`;
    -- protects mid-meal crash recovery, NFR-R2).
    session_last_seen_at  TIMESTAMPTZ  NOT NULL,
    -- Peak simultaneous guests seated during this sitting (>= 1; stabilized in RAM
    -- against tracker ID flicker so departures/flickers never double-count guests).
    max_party_size        SMALLINT     NOT NULL,
    -- Cached mid-meal camera-outage seconds while guests stayed seated (NFR-R3),
    -- subtracted from stay duration without requiring a gap join on every query.
    outage_sec            REAL         NOT NULL DEFAULT 0,
    -- TRUE when guests departed unseen during a camera outage (upper bound anchored
    -- pre-outage); FALSE when departure was observed live.
    closed_during_outage  BOOLEAN      NOT NULL DEFAULT FALSE,

    -- Prefer soft-disabling retired tables in config.tables so historical guest
    -- counts and stay-duration averages remain intact.
    CONSTRAINT fk_table_sessions_table
        FOREIGN KEY (table_id)
        REFERENCES config.tables (table_id)
        ON DELETE RESTRICT,

    -- Half-open `[start, end)` or open `[start, )`; allows back-to-back table turns.
    CONSTRAINT chk_table_sessions_period
        CHECK (
            NOT isempty(session_period)
            AND lower(session_period) IS NOT NULL
            AND lower_inc(session_period)
            AND (upper_inf(session_period) OR NOT upper_inc(session_period))
        ),

    CONSTRAINT chk_table_sessions_last_seen
        CHECK (session_last_seen_at >= lower(session_period)),

    -- A confirmed guest sitting must contain at least one seated guest.
    CONSTRAINT chk_table_sessions_party_size
        CHECK (max_party_size >= 1),

    CONSTRAINT chk_table_sessions_outage_non_negative
        CHECK (outage_sec >= 0),

    -- Allows unlimited closed historical sittings per table while strictly blocking
    -- overlapping or duplicate open sittings; its GiST index also accelerates
    -- per-table TablesPage history and overlap lookups.
    CONSTRAINT excl_table_sessions_no_overlap
        EXCLUDE USING gist (
            table_id WITH =,
            session_period WITH &&
        )
);

-- Tiny partial index keeping startup crash-recovery lookups sub-millisecond (NFR-R2).
CREATE INDEX IF NOT EXISTS idx_open_table_sessions
    ON silver.table_sessions (table_id)
    WHERE upper_inf(session_period);

-- Accelerates date-range KPIs, peak-hour customer charts, and replay windows.
CREATE INDEX IF NOT EXISTS idx_table_sessions_occupied_at
    ON silver.table_sessions ((lower(session_period)));


-- ============================================================================
-- 5. silver.service_visits
-- ============================================================================
-- Purpose:
--   Every verified waiter stop near a table (<= 1.0 m for >= 3 s), including
--   visits to empty tables (wiping/bussing). Links to table_sessions to derive
--   KPI #2 (first-contact wait, 2-min SLA, avg/p50/p90 wait) and KPI #6
--   (distinct tables served per waiter).
--   Note: Wait-time queries exclude sittings where silver.camera_gaps overlaps
--   `tstzrange(lower(session_period), lower(first_visit_period), '[)')` (NFR-R3).
-- Retention:
--   Long-term (supports historical wait-time & SLA analytics).
-- ============================================================================
CREATE TABLE IF NOT EXISTS silver.service_visits (
    visit_id      BIGSERIAL    PRIMARY KEY,
    -- Half-open visit window `[started_at, ended_at)` when complete, or
    -- `[started_at, )` (`upper_inf(visit_period) = TRUE`) while the waiter is
    -- still standing at the table. Start bound is backdated past >= 3 s dwell.
    visit_period  tstzrange    NOT NULL,
    -- Waiter who made the visit; nullable ONLY so right-to-delete (NFR-S4) can
    -- anonymize the row (`ON DELETE SET NULL`) without wiping venue wait stats.
    staff_id      TEXT         NULL,
    table_id      TEXT         NOT NULL,
    -- Active guest sitting during this visit; NULL when servicing an empty table.
    session_id    BIGINT       NULL,

    -- Right-to-delete (NFR-S4): anonymizes staff identity while preserving the
    -- restaurant-wide timestamp needed for wait-time and 2-min SLA metrics.
    CONSTRAINT fk_service_visits_staff
        FOREIGN KEY (staff_id)
        REFERENCES config.staff_info (staff_id)
        ON DELETE SET NULL,

    CONSTRAINT fk_service_visits_table
        FOREIGN KEY (table_id)
        REFERENCES config.tables (table_id)
        ON DELETE RESTRICT,

    CONSTRAINT fk_service_visits_session
        FOREIGN KEY (session_id)
        REFERENCES silver.table_sessions (session_id)
        ON DELETE SET NULL,

    -- Half-open `[start, end)` or open `[start, )`; allows back-to-back visits.
    CONSTRAINT chk_service_visits_period
        CHECK (
            NOT isempty(visit_period)
            AND lower(visit_period) IS NOT NULL
            AND lower_inc(visit_period)
            AND (upper_inf(visit_period) OR NOT upper_inc(visit_period))
        ),

    -- Blocks overlapping visits (and > 1 open visit) per (staff_id, table_id).
    -- `WHERE (staff_id IS NOT NULL)` keeps anonymized right-to-delete rows
    -- collision-free even if two deleted waiters visited the same table at once.
    CONSTRAINT excl_service_visits_no_overlap
        EXCLUDE USING gist (
            staff_id WITH =,
            table_id WITH =,
            visit_period WITH &&
        )
        WHERE (staff_id IS NOT NULL)
);

-- Tiny partial index speeding up startup crash-recovery lookups of live visits.
CREATE INDEX IF NOT EXISTS idx_open_service_visits
    ON silver.service_visits (staff_id, table_id)
    WHERE upper_inf(visit_period);

-- Partial FK index accelerating MIN(lower(visit_period)) - lower(session_period)
-- joins; skips empty-table visits (session_id IS NULL).
CREATE INDEX IF NOT EXISTS idx_service_visits_session_id
    ON silver.service_visits (session_id)
    WHERE session_id IS NOT NULL;

-- Accelerates daily event drill-downs (FR-4.5), distinct tables served, and
-- atomic replay-window deletes/inserts.
CREATE INDEX IF NOT EXISTS idx_service_visits_started_at
    ON silver.service_visits ((lower(visit_period)));
