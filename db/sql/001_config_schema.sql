-- ============================================================================
-- CrewVision — Config Layer PostgreSQL DDL (`schema: config`)
-- ============================================================================
-- Responsibility:
--   Stores human-managed master data, spatial/camera calibration, staff roster
--   and assignments, typed system thresholds/retention policies, RBAC user
--   accounts, and optional configuration audit entries.
--
-- Companion Docs:
--   - schema.md (Config layer architecture & table specification)
--   - ../DATABASE_HANDOFF.md (cross-layer database overview)
--   - ../silver_layer/schema_stages/silver_schema.sql (consumes FKs below)
--   - ../quarantine_layer/schema_stages/schema_unnormalized.md (consumes staff/camera FKs)
--
-- Execution Order (Strict DAG — Zero Circular Foreign Keys):
--   Run this file BEFORE `silver_schema.sql` and `quarantine` migrations:
--     1. config.users
--     2. config.floor_zone_info   (FK target for silver.staff_states)
--     3. config.cameras           (FK target for silver.camera_gaps & quarantine)
--     4. config.tables            (FK target for silver.table_sessions & service_visits)
--     5. config.staff_info        (FK target for silver.* & quarantine)
--     6. config.staff_assignments
--     7. config.system_settings   (singleton row seeded idempotently)
--     8. config.audit_log
--
-- Security & Privacy Rules:
--   - Never store plaintext user passwords (`password_hash` stores Argon2id/bcrypt only, NFR-S3).
--   - Never store plaintext RTSP camera passwords in `config.cameras`; load camera
--     credentials from local environment variables or an OS secret store at runtime.
--   - Soft-disable retired cameras, tables, and floor zones via `is_active = FALSE`
--     because Silver references them with `ON DELETE RESTRICT`.
--   - `config.staff_info` supports both soft-deactivation (`is_active = FALSE` when
--     an employee leaves and history must remain) and hard `DELETE` for right-to-delete
--     requests (`NFR-S4`, Egypt PDPL Law 151/2020).
--
-- Interval Standard (Permanent Across All CrewVision DDLs):
--   Arbitrary start/end intervals (`config.staff_assignments.assignment_period`)
--   use PostgreSQL `tstzrange` with half-open `[start, end)` when closed and
--   `[start, )` (`upper_inf(col) = TRUE`) while active, paired with `btree_gist`
--   `EXCLUDE USING gist` overlap prevention.
--
-- Idempotency:
--   Uses `IF NOT EXISTS` on extension, schema, tables, and indexes, plus
--   `ON CONFLICT (setting_id) DO NOTHING` on the singleton settings seed.
-- ============================================================================

-- Required so `config.staff_assignments` can combine scalar equality (`=`)
-- with `tstzrange` overlap (`&&`) inside the same GiST EXCLUDE constraint.
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE SCHEMA IF NOT EXISTS config;


-- ============================================================================
-- 1. config.users
-- ============================================================================
-- Purpose:
--   Authenticated desktop/dashboard accounts supporting role-based access
--   control (`administrator`, `manager`) per FR-10.4 and NFR-S3.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.users (
    user_id        BIGSERIAL    PRIMARY KEY,
    username       TEXT         NOT NULL UNIQUE,
    display_name   TEXT         NOT NULL,
    -- Password hash ONLY (e.g., Argon2id or bcrypt). Never persist plaintext secrets.
    password_hash  TEXT         NOT NULL,
    -- RBAC role governing access to configuration, Quarantine assignment, and reports.
    role           TEXT         NOT NULL,
    -- Soft-disable revoked accounts while preserving audit_log & updated_by references.
    is_active      BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT now(),
    last_login_at  TIMESTAMPTZ  NULL,

    CONSTRAINT chk_config_users_username
        CHECK (length(trim(username)) > 0),

    CONSTRAINT chk_config_users_display_name
        CHECK (length(trim(display_name)) > 0),

    CONSTRAINT chk_config_users_password_hash
        CHECK (length(trim(password_hash)) > 0),

    CONSTRAINT chk_config_users_role
        CHECK (role IN ('administrator', 'manager'))
);


-- ============================================================================
-- 2. config.floor_zone_info
-- ============================================================================
-- Purpose:
--   Logical 2D floor-plan polygons (`main_hall`, `service_counter`, `entrance`,
--   `break_room`, `kitchen`) supporting FR-3.1, FR-3.5, and FR-7.1.
-- Compatibility:
--   Preserves original `floor_zone_id` and `floor_zone_name` column names
--   referenced by `silver.staff_states`.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.floor_zone_info (
    floor_zone_id       TEXT         PRIMARY KEY,
    floor_zone_name     TEXT         NOT NULL,
    -- Functional classification driving zone occupancy, capacity, and break logic.
    zone_type           TEXT         NOT NULL,
    -- Optional normalized floor polygon `[[norm_x, norm_y], ...]` (>= 3 vertices).
    polygon_norm        JSONB        NULL,
    -- Default static zone capacity C_z (customers or persons); NULL if unset.
    capacity            INTEGER      NULL,
    -- Optional period-dependent capacity overrides (FR-3.5, OI-7), e.g., {"lunch": 40}.
    capacity_by_period  JSONB        NULL,
    -- UI rendering order (e.g., Gantt row ordering on StaffPage).
    display_order       SMALLINT     NOT NULL DEFAULT 0,
    -- Soft-disable retired zones instead of deleting to satisfy Silver ON DELETE RESTRICT.
    is_active           BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),

    CONSTRAINT chk_config_floor_zone_id
        CHECK (length(trim(floor_zone_id)) > 0),

    CONSTRAINT chk_config_floor_zone_name
        CHECK (length(trim(floor_zone_name)) > 0),

    CONSTRAINT chk_config_floor_zone_type
        CHECK (zone_type IN ('dining', 'kitchen', 'entrance', 'break', 'service')),

    CONSTRAINT chk_config_floor_zone_polygon
        CHECK (
            polygon_norm IS NULL
            OR (jsonb_typeof(polygon_norm) = 'array' AND jsonb_array_length(polygon_norm) >= 3)
        ),

    CONSTRAINT chk_config_floor_zone_capacity
        CHECK (capacity IS NULL OR capacity >= 1),

    CONSTRAINT chk_config_floor_zone_capacity_by_period
        CHECK (capacity_by_period IS NULL OR jsonb_typeof(capacity_by_period) = 'object')
);


-- ============================================================================
-- 3. config.cameras
-- ============================================================================
-- Purpose:
--   Physical camera streams and their 4-point planar homography calibration
--   metadata (FR-7.2, FR-7.5, FR-10.5, FR-11.1-11.2, vision/config.json,
--   vision/floor_mapper.py).
-- Compatibility:
--   Satisfies FK `silver.camera_gaps.camera_zone_id -> config.cameras(camera_zone_id)`
--   and Quarantine Q-11 alignment.
-- Security Note:
--   RTSP passwords MUST NOT be stored here; load them from local env vars or
--   an OS secret store keyed by `camera_zone_id`.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.cameras (
    -- Matches `Scene.get_zone_id()` stringified (`'51'`, `'cam_main_hall'`).
    camera_zone_id          TEXT         PRIMARY KEY,
    camera_name             TEXT         NOT NULL,
    -- Matches `vision/config.json` `input_type` (e.g., 'RTSP Camera Stream').
    input_type              TEXT         NOT NULL DEFAULT 'RTSP Camera Stream',
    camera_ip               TEXT         NULL,
    camera_port             INTEGER      NULL,
    -- RTSP stream suffix (e.g., 'stream1'). Credentials live outside PostgreSQL.
    stream_path             TEXT         NULL,
    -- Optional crop region `[x, y, width, height]` in full-frame camera pixels.
    frame_region            JSONB        NULL,
    -- Per-camera processing cap (SRS C-4 / FR-11.2 default: 5.0 fps; max 30.0 fps).
    target_fps              REAL         NOT NULL DEFAULT 5.0,
    -- Calibrated physical floor dimensions in metres used by FloorMapper.
    floor_width_m           REAL         NOT NULL DEFAULT 8.0,
    floor_height_m          REAL         NOT NULL DEFAULT 6.0,
    -- >= 4 clicked Z=0 floor corner points `[[u, v], ...]` for homography fitting.
    calibration_points      JSONB        NULL,
    -- Fitted 3x3 planar homography matrix H stored as 3 rows of 3 floats.
    homography_matrix       JSONB        NULL,
    -- Mean reprojection error (metres) reported to admin (FR-7.5).
    reprojection_error_m    REAL         NULL,
    -- Resolution `[W_z, H_z]` at which calibration points were captured (ratio guard).
    calibration_resolution  JSONB        NULL,
    -- Soft-disable retired cameras to satisfy silver.camera_gaps ON DELETE RESTRICT.
    is_active               BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at              TIMESTAMPTZ  NOT NULL DEFAULT now(),

    CONSTRAINT chk_config_cameras_id
        CHECK (length(trim(camera_zone_id)) > 0),

    CONSTRAINT chk_config_cameras_name
        CHECK (length(trim(camera_name)) > 0),

    CONSTRAINT chk_config_cameras_input_type
        CHECK (length(trim(input_type)) > 0),

    CONSTRAINT chk_config_cameras_port
        CHECK (camera_port IS NULL OR (camera_port BETWEEN 1 AND 65535)),

    CONSTRAINT chk_config_cameras_frame_region
        CHECK (
            frame_region IS NULL
            OR (jsonb_typeof(frame_region) = 'array' AND jsonb_array_length(frame_region) = 4)
        ),

    CONSTRAINT chk_config_cameras_target_fps
        CHECK (target_fps > 0 AND target_fps <= 30.0),

    CONSTRAINT chk_config_cameras_floor_dims
        CHECK (floor_width_m > 0 AND floor_height_m > 0),

    CONSTRAINT chk_config_cameras_calibration_points
        CHECK (
            calibration_points IS NULL
            OR (jsonb_typeof(calibration_points) = 'array' AND jsonb_array_length(calibration_points) >= 4)
        ),

    CONSTRAINT chk_config_cameras_homography_matrix
        CHECK (
            homography_matrix IS NULL
            OR (jsonb_typeof(homography_matrix) = 'array' AND jsonb_array_length(homography_matrix) = 3)
        ),

    CONSTRAINT chk_config_cameras_reproj_error
        CHECK (reprojection_error_m IS NULL OR reprojection_error_m >= 0),

    CONSTRAINT chk_config_cameras_calibration_resolution
        CHECK (
            calibration_resolution IS NULL
            OR (jsonb_typeof(calibration_resolution) = 'array' AND jsonb_array_length(calibration_resolution) = 2)
        )
);


-- ============================================================================
-- 4. config.tables
-- ============================================================================
-- Purpose:
--   Authoritative registry of dining tables, their owning camera stream and
--   logical floor zone, pixel detection region required by VisionEngine, and
--   calibrated floor-plane geometry (FR-8.1, FR-10.5, APP-02, ui/data_models.py).
-- Compatibility:
--   Satisfies FKs from `silver.table_sessions` and `silver.service_visits`.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.tables (
    -- Matches `vision/config.json` & `VTable.get_id()` stringified (`'51-table-1'`, `'1'`).
    table_id            TEXT         PRIMARY KEY,
    -- Physical camera feed observing this table (soft-disable retired cameras).
    camera_zone_id      TEXT         NOT NULL,
    -- Logical floor polygon containing this table (e.g., `'main_hall'`, `'terrace'`).
    floor_zone_id       TEXT         NOT NULL,
    -- Human-readable label shown in PyQt6 UI (e.g., `'Table 01'`).
    label               TEXT         NOT NULL,
    seats               SMALLINT     NOT NULL DEFAULT 4,
    -- Full-frame pixel box `[x, y, width, height]` required by VisionEngine.
    camera_region       JSONB        NOT NULL,
    -- Optional refined camera-space polygon `[[u, v], ...]` (>= 3 vertices).
    camera_polygon      JSONB        NULL,
    -- Optional chair-padded normalized floor polygon `[[norm_x, norm_y], ...]` for CV-03.
    floor_polygon_norm  JSONB        NULL,
    -- Optional normalized table center `[norm_x, norm_y]` (c_T in SRS Appendix A.6).
    floor_center_norm   JSONB        NULL,
    -- Optional schematic grid coordinates for LiveFloorMapWidget / TablesPage layout.
    grid_row            SMALLINT     NULL,
    grid_col            SMALLINT     NULL,
    -- Soft-disable retired tables to preserve historical guest/session analytics.
    is_active           BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ  NOT NULL DEFAULT now(),

    CONSTRAINT fk_config_tables_camera
        FOREIGN KEY (camera_zone_id)
        REFERENCES config.cameras (camera_zone_id)
        ON DELETE RESTRICT,

    CONSTRAINT fk_config_tables_floor_zone
        FOREIGN KEY (floor_zone_id)
        REFERENCES config.floor_zone_info (floor_zone_id)
        ON DELETE RESTRICT,

    CONSTRAINT chk_config_tables_id
        CHECK (length(trim(table_id)) > 0),

    CONSTRAINT chk_config_tables_label
        CHECK (length(trim(label)) > 0),

    CONSTRAINT chk_config_tables_seats
        CHECK (seats >= 1),

    CONSTRAINT chk_config_tables_camera_region
        CHECK (jsonb_typeof(camera_region) = 'array' AND jsonb_array_length(camera_region) = 4),

    CONSTRAINT chk_config_tables_camera_polygon
        CHECK (
            camera_polygon IS NULL
            OR (jsonb_typeof(camera_polygon) = 'array' AND jsonb_array_length(camera_polygon) >= 3)
        ),

    CONSTRAINT chk_config_tables_floor_polygon
        CHECK (
            floor_polygon_norm IS NULL
            OR (jsonb_typeof(floor_polygon_norm) = 'array' AND jsonb_array_length(floor_polygon_norm) >= 3)
        ),

    CONSTRAINT chk_config_tables_floor_center
        CHECK (
            floor_center_norm IS NULL
            OR (jsonb_typeof(floor_center_norm) = 'array' AND jsonb_array_length(floor_center_norm) = 2)
        ),

    CONSTRAINT chk_config_tables_grid_coords
        CHECK (
            (grid_row IS NULL OR grid_row >= 0)
            AND (grid_col IS NULL OR grid_col >= 0)
        )
);

-- Speeds up VisionEngine/CV-03 lookup of tables per camera and zone rollups.
CREATE INDEX IF NOT EXISTS idx_config_tables_camera
    ON config.tables (camera_zone_id);

CREATE INDEX IF NOT EXISTS idx_config_tables_floor_zone
    ON config.tables (floor_zone_id);


-- ============================================================================
-- 5. config.staff_info
-- ============================================================================
-- Purpose:
--   Authoritative employee roster (FR-9.4, StaffPage UI) supporting persistent
--   staff identity and right-to-delete compliance (NFR-S4).
-- Compatibility:
--   Preserves original `staff_id` and `name` column names referenced by
--   `silver.staff_distance_walked`, `silver.staff_states`, `silver.service_visits`,
--   and `quarantine.unknown_staff_tracks`.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.staff_info (
    -- Permanent employee identifier matching `VStaff.get_staff_id()` (e.g., 'ST-001').
    staff_id               TEXT         PRIMARY KEY,
    name                   TEXT         NOT NULL,
    -- Short avatar badge initials for UI cards (1-4 chars, e.g., 'AM').
    initials               TEXT         NULL,
    -- Job role shown in StaffPage (e.g., 'Waiter', 'Host', 'Supervisor').
    role                   TEXT         NOT NULL DEFAULT 'Waiter',
    -- Optional visual ID aid / numbered badge / OSNet enrollment tag (FR-9.4).
    id_aid                 TEXT         NULL,
    -- Optional hex avatar color (e.g., '#3B82F6') for consistent UI markers.
    avatar_color           TEXT         NULL,
    -- Optional default floor zone assigned when adding staff in StaffPage.
    default_floor_zone_id  TEXT         NULL,
    -- Soft-deactivate departing staff while keeping history; hard DELETE triggers
    -- NFR-S4 right-to-delete cascade/anonymization across Silver & Quarantine.
    is_active              BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at             TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at             TIMESTAMPTZ  NOT NULL DEFAULT now(),

    CONSTRAINT fk_config_staff_default_zone
        FOREIGN KEY (default_floor_zone_id)
        REFERENCES config.floor_zone_info (floor_zone_id)
        ON DELETE SET NULL,

    CONSTRAINT chk_config_staff_id
        CHECK (length(trim(staff_id)) > 0),

    CONSTRAINT chk_config_staff_name
        CHECK (length(trim(name)) > 0),

    CONSTRAINT chk_config_staff_initials
        CHECK (initials IS NULL OR (length(trim(initials)) BETWEEN 1 AND 4)),

    CONSTRAINT chk_config_staff_role
        CHECK (length(trim(role)) > 0),

    CONSTRAINT chk_config_staff_avatar_color
        CHECK (avatar_color IS NULL OR avatar_color ~ '^#[0-9A-Fa-f]{6}$')
);

-- Accelerates StaffPage roster views showing active employees sorted by role/name.
CREATE INDEX IF NOT EXISTS idx_config_staff_active
    ON config.staff_info (role, name)
    WHERE is_active = TRUE;


-- ============================================================================
-- 6. config.staff_assignments
-- ============================================================================
-- Purpose:
--   Time-bounded staff-to-zone (FR-5.2) and staff-to-table (KPI #6) shift
--   assignments, kept separate from actual tables *served* in `silver.service_visits`.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.staff_assignments (
    assignment_id      BIGSERIAL    PRIMARY KEY,
    staff_id           TEXT         NOT NULL,
    -- Optional logical floor zone assignment (at least one of zone or table required).
    floor_zone_id      TEXT         NULL,
    -- Optional specific table assignment (overrides/narrows zone assignment).
    table_id           TEXT         NULL,
    -- Half-open `[start, end)` when ended or `[start, )` (`upper_inf = TRUE`) while active.
    assignment_period  tstzrange    NOT NULL,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT now(),

    -- Right-to-delete (NFR-S4): removing an employee erases their assignment rows.
    CONSTRAINT fk_config_assignments_staff
        FOREIGN KEY (staff_id)
        REFERENCES config.staff_info (staff_id)
        ON DELETE CASCADE,

    CONSTRAINT fk_config_assignments_floor_zone
        FOREIGN KEY (floor_zone_id)
        REFERENCES config.floor_zone_info (floor_zone_id)
        ON DELETE RESTRICT,

    CONSTRAINT fk_config_assignments_table
        FOREIGN KEY (table_id)
        REFERENCES config.tables (table_id)
        ON DELETE RESTRICT,

    CONSTRAINT chk_staff_assignments_target
        CHECK (floor_zone_id IS NOT NULL OR table_id IS NOT NULL),

    -- Half-open `[start, end)` or open `[start, )`; allows back-to-back shift handovers.
    CONSTRAINT chk_staff_assignments_period
        CHECK (
            NOT isempty(assignment_period)
            AND lower(assignment_period) IS NOT NULL
            AND lower_inc(assignment_period)
            AND (upper_inf(assignment_period) OR NOT upper_inc(assignment_period))
        ),

    -- Prevents duplicate overlapping assignments for the same (staff_id, table_id).
    CONSTRAINT excl_staff_assignments_table_no_overlap
        EXCLUDE USING gist (
            staff_id WITH =,
            table_id WITH =,
            assignment_period WITH &&
        )
        WHERE (table_id IS NOT NULL),

    -- Prevents duplicate overlapping zone-only assignments for the same (staff_id, floor_zone_id).
    CONSTRAINT excl_staff_assignments_zone_no_overlap
        EXCLUDE USING gist (
            staff_id WITH =,
            floor_zone_id WITH =,
            assignment_period WITH &&
        )
        WHERE (floor_zone_id IS NOT NULL AND table_id IS NULL)
);

-- Instant lookup of currently active shift assignments per waiter.
CREATE INDEX IF NOT EXISTS idx_open_staff_assignments
    ON config.staff_assignments (staff_id)
    WHERE upper_inf(assignment_period);


-- ============================================================================
-- 7. config.system_settings
-- ============================================================================
-- Purpose:
--   Singleton typed configuration table storing SRS Appendix C KPI thresholds
--   and Medallion retention/privacy parameters (FR-2.5, FR-3.3, FR-6.2,
--   FR-10.3, FR-10.5, NFR-M4).
-- Why Typed Singleton Instead of Generic Key-Value:
--   Lets PostgreSQL enforce numeric bounds, allowed bin sizes, and the
--   cross-layer retention invariant (`bronze_retention_days >= quarantine_retention_days`)
--   directly at the database layer without string-parsing bugs.
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.system_settings (
    -- Singleton lock: only row `setting_id = 1` may exist.
    setting_id                           SMALLINT     PRIMARY KEY DEFAULT 1,
    -- Idle speed threshold in metres/second (SRS Appendix C default: 0.2 m/s).
    v_idle_mps                           REAL         NOT NULL DEFAULT 0.2,
    -- Consecutive low-speed seconds to classify as idle (SRS default: 30 s).
    tau_idle_sec                         REAL         NOT NULL DEFAULT 30.0,
    -- Consecutive break-zone/off-camera seconds to classify as break (SRS default: 5 min).
    tau_break_sec                        REAL         NOT NULL DEFAULT 300.0,
    -- Waiter-to-table contact radius in metres (SRS default: 1.0 m).
    service_radius_m                     REAL         NOT NULL DEFAULT 1.0,
    -- Dwell seconds inside service_radius_m to confirm a visit (SRS default: 3 s).
    tau_contact_sec                      REAL         NOT NULL DEFAULT 3.0,
    -- Arrival/departure table occupancy debounce seconds (SRS default: 10 s).
    tau_debounce_sec                     REAL         NOT NULL DEFAULT 10.0,
    -- First-contact SLA wait target in seconds (SRS default: 2 min = 120 s).
    first_contact_target_sec             REAL         NOT NULL DEFAULT 120.0,
    -- Missing-stream duration before logging a `silver.camera_gaps` outage (default: 5 s).
    outage_threshold_sec                 REAL         NOT NULL DEFAULT 5.0,
    -- Zone occupancy rollup bin size in minutes (SRS FR-3.3 default: 15 min).
    aggregation_bin_min                  SMALLINT     NOT NULL DEFAULT 15,
    -- Bronze semantic change dead-band threshold in pixels (default: 10 px).
    bronze_deadband_px                   REAL         NOT NULL DEFAULT 10.0,
    -- Minimum OSNet Re-ID confidence before routing track to Quarantine.
    reid_confidence_threshold            REAL         NOT NULL DEFAULT 0.70,
    -- Long-term configurable Bronze archive retention (days; default 365).
    bronze_retention_days                INTEGER      NOT NULL DEFAULT 365,
    -- Rolling Silver `staff_states` retention after Gold rollup (days; default 14).
    silver_staff_states_retention_days   INTEGER      NOT NULL DEFAULT 14,
    -- Closed Quarantine inbox record retention (days; default 30).
    quarantine_retention_days            INTEGER      NOT NULL DEFAULT 30,
    -- Strict NFR-S2 default (FALSE). Enable only after explicit exception approval.
    allow_quarantine_snapshots           BOOLEAN      NOT NULL DEFAULT FALSE,
    updated_at                           TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_by                           BIGINT       NULL,

    CONSTRAINT fk_config_settings_updated_by
        FOREIGN KEY (updated_by)
        REFERENCES config.users (user_id)
        ON DELETE SET NULL,

    CONSTRAINT chk_config_settings_singleton
        CHECK (setting_id = 1),

    CONSTRAINT chk_config_settings_v_idle
        CHECK (v_idle_mps > 0),

    CONSTRAINT chk_config_settings_tau_idle
        CHECK (tau_idle_sec > 0),

    CONSTRAINT chk_config_settings_tau_break
        CHECK (tau_break_sec >= tau_idle_sec),

    CONSTRAINT chk_config_settings_service_radius
        CHECK (service_radius_m > 0),

    CONSTRAINT chk_config_settings_tau_contact
        CHECK (tau_contact_sec > 0),

    CONSTRAINT chk_config_settings_tau_debounce
        CHECK (tau_debounce_sec > 0),

    CONSTRAINT chk_config_settings_first_contact
        CHECK (first_contact_target_sec > 0),

    CONSTRAINT chk_config_settings_outage_threshold
        CHECK (outage_threshold_sec > 0),

    CONSTRAINT chk_config_settings_agg_bin
        CHECK (aggregation_bin_min IN (1, 5, 10, 15, 30, 60)),

    CONSTRAINT chk_config_settings_bronze_deadband
        CHECK (bronze_deadband_px >= 0),

    CONSTRAINT chk_config_settings_reid_confidence
        CHECK (reid_confidence_threshold >= 0.0 AND reid_confidence_threshold <= 1.0),

    CONSTRAINT chk_config_settings_retention_positive
        CHECK (
            bronze_retention_days >= 1
            AND silver_staff_states_retention_days >= 1
            AND quarantine_retention_days >= 1
        ),

    -- Guarantees Bronze raw spans always outlive Quarantine & Silver rolling retention,
    -- so pending Quarantine tracks can always be replayed into Silver (Q-4).
    CONSTRAINT chk_settings_retention_order
        CHECK (
            bronze_retention_days >= quarantine_retention_days
            AND bronze_retention_days >= silver_staff_states_retention_days
        )
);

-- Seed the single default configuration row idempotently.
INSERT INTO config.system_settings (setting_id)
VALUES (1)
ON CONFLICT (setting_id) DO NOTHING;


-- ============================================================================
-- 8. config.audit_log
-- ============================================================================
-- Purpose:
--   Optional configuration, export, and access audit log (NFR-S6 [Could]).
-- ============================================================================
CREATE TABLE IF NOT EXISTS config.audit_log (
    audit_id      BIGSERIAL    PRIMARY KEY,
    -- Nullable so deleting/anonymizing a user record never erases historical audit entries.
    user_id       BIGINT       NULL,
    -- Short action verb (e.g., 'UPDATE_SETTINGS', 'ASSIGN_TRACK', 'EXPORT_CSV').
    action        TEXT         NOT NULL,
    -- Affected schema/table name (e.g., 'config.tables', 'quarantine.unknown_staff_tracks').
    target_table  TEXT         NOT NULL,
    -- Stringified PK of affected row (NULL for bulk actions).
    target_id     TEXT         NULL,
    -- Optional structured diff or context payload (never raw secrets or passwords).
    details       JSONB        NULL,
    occurred_at   TIMESTAMPTZ  NOT NULL DEFAULT now(),

    CONSTRAINT fk_config_audit_user
        FOREIGN KEY (user_id)
        REFERENCES config.users (user_id)
        ON DELETE SET NULL,

    CONSTRAINT chk_config_audit_action
        CHECK (length(trim(action)) > 0),

    CONSTRAINT chk_config_audit_target_table
        CHECK (length(trim(target_table)) > 0)
);

-- Accelerates newest-first audit review queries in admin Settings.
CREATE INDEX IF NOT EXISTS idx_config_audit_occurred_at
    ON config.audit_log (occurred_at DESC);
