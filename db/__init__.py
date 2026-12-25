"""CrewVision PostgreSQL Silver-layer persistence package (APP-04).

Exports configuration loading, idempotent schema migrations, startup crash
recovery, `vision/config.json` sync, event translation, and the non-blocking
background writer wired into `CrewVisionMainWindow`.
"""

from db.config import DatabaseSettings, load_database_settings, masked_dsn
from db.config_sync import (
    ensure_camera_and_zone,
    ensure_staff,
    ensure_table,
    sync_vision_config,
)
from db.migrations import MIGRATION_FILES, SQL_DIR, apply_migrations, run_startup_crash_recovery
from db.silver_persistence import SilverEventPersistence
from db.writer import SilverEventWriter

__all__ = [
    "DatabaseSettings",
    "MIGRATION_FILES",
    "SQL_DIR",
    "SilverEventPersistence",
    "SilverEventWriter",
    "apply_migrations",
    "ensure_camera_and_zone",
    "ensure_staff",
    "ensure_table",
    "load_database_settings",
    "masked_dsn",
    "run_startup_crash_recovery",
    "sync_vision_config",
]
