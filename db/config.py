"""Database connection configuration and credential-safe DSN helpers (APP-04).

Responsibility:
    Loads runtime settings for the CrewVision PostgreSQL Silver-layer writer
    from process environment variables and an optional repository-root `.env`
    file without pulling in third-party dotenv packages.

External Contracts:
    - Consumed by `db.writer.SilverEventWriter` and `ui.main_window`.
    - Enforces `SRS NFR-S3` hygiene via `masked_dsn()` so database passwords
      are never emitted into logs or terminal output.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

# Repository root (`<repo>/db/config.py` -> `<repo>`).
_REPO_ROOT = Path(__file__).resolve().parents[1]
# Default location for optional local environment overrides (gitignored).
DEFAULT_ENV_PATH = _REPO_ROOT / ".env"
# Local Docker Compose defaults matching `docker-compose.yml` and `.env.example`.
DEFAULT_DB_USER = "crewvision"
DEFAULT_DB_PASSWORD = "crewvision_dev"
DEFAULT_DB_NAME = "crewvision"
DEFAULT_DB_HOST = "localhost"
DEFAULT_DB_PORT = "5432"

_FALSE_VALUES = frozenset({"0", "false", "no", "off", "disabled"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on", "enabled"})


@dataclass(frozen=True)
class DatabaseSettings:
    """Immutable runtime settings controlling the background Silver DB writer."""

    # Master switch allowing UI/tests to disable background PostgreSQL connections cleanly.
    enabled: bool = True
    # Opt-in dev flag allowing SimpleStreamGenerator scenes to enqueue into PostgreSQL.
    # Kept False by default so simulator/demo frames never pollute real venue Silver data.
    allow_simulator: bool = False
    # Full psycopg v3 PostgreSQL connection URI.
    dsn: str = (
        f"postgresql://{DEFAULT_DB_USER}:{DEFAULT_DB_PASSWORD}"
        f"@{DEFAULT_DB_HOST}:{DEFAULT_DB_PORT}/{DEFAULT_DB_NAME}"
    )
    # TCP/auth handshake timeout (seconds) so an offline DB never stalls shutdown or reconnect loops.
    connect_timeout_sec: float = 3.0
    # Maximum number of queued Silver events committed per database transaction.
    batch_size: int = 50
    # Sleep duration (seconds) between queue polls when no events are waiting.
    poll_interval_sec: float = 0.1
    # Initial reconnect delay (seconds) after an OperationalError/InterfaceError.
    backoff_initial_sec: float = 1.0
    # Upper cap (seconds) for exponential reconnect backoff during long LAN/DB outages.
    backoff_max_sec: float = 30.0


def _parse_dotenv(env_path: Path) -> dict[str, str]:
    """Parse simple `KEY=VALUE` pairs from a `.env` file without external dependencies.

    Ignores blank lines, comment lines starting with `#`, and optional `export `
    prefixes. Strips matching single or double quotes around values. Returns an
    empty dict when `env_path` does not exist.
    """
    if not env_path.is_file():
        return {}

    parsed: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        # Strip only matching outer quotes so passwords containing quotes stay intact.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        parsed[key] = value
    return parsed


def _parse_bool(raw: str | None, default: bool) -> bool:
    """Parse common truthy/falsy env strings, falling back to `default` when unset/blank."""
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUE_VALUES:
        return True
    if norm in _FALSE_VALUES:
        return False
    return default


def _parse_positive_float(raw: str | None, default: float) -> float:
    """Parse a strictly positive finite float from an env value, else return `default`."""
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return val if val > 0.0 else default


def _parse_positive_int(raw: str | None, default: int) -> int:
    """Parse a strictly positive integer from an env value, else return `default`."""
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return val if val >= 1 else default


def load_database_settings(env_path: Path | None = None) -> DatabaseSettings:
    """Build `DatabaseSettings` from `os.environ` with `.env` fallback values.

    Process environment variables always take precedence over `.env` entries so
    tests, CI, and container runtimes can override local developer settings
    without editing files on disk.
    """
    target_env = env_path if env_path is not None else DEFAULT_ENV_PATH
    dotenv_values = _parse_dotenv(target_env)

    def get_var(name: str) -> str | None:
        if name in os.environ:
            return os.environ[name]
        return dotenv_values.get(name)

    enabled = _parse_bool(get_var("CREWVISION_DB_ENABLED"), default=True)
    allow_simulator = _parse_bool(get_var("CREWVISION_DB_ALLOW_SIMULATOR"), default=False)
    explicit_dsn = get_var("CREWVISION_DB_DSN")
    if explicit_dsn and explicit_dsn.strip():
        dsn = explicit_dsn.strip()
    else:
        # Compose URI from POSTGRES_* (Docker Compose) or libpq PG* variables.
        user = get_var("POSTGRES_USER") or get_var("PGUSER") or DEFAULT_DB_USER
        password = get_var("POSTGRES_PASSWORD") or get_var("PGPASSWORD") or DEFAULT_DB_PASSWORD
        host = get_var("POSTGRES_HOST") or get_var("PGHOST") or DEFAULT_DB_HOST
        port = get_var("POSTGRES_PORT") or get_var("PGPORT") or DEFAULT_DB_PORT
        dbname = get_var("POSTGRES_DB") or get_var("PGDATABASE") or DEFAULT_DB_NAME
        dsn = (
            f"postgresql://{quote(user, safe='')}:{quote(password, safe='')}"
            f"@{host}:{port}/{quote(dbname, safe='')}"
        )

    backoff_initial = _parse_positive_float(get_var("CREWVISION_DB_BACKOFF_INITIAL_SEC"), 1.0)
    backoff_max = _parse_positive_float(get_var("CREWVISION_DB_BACKOFF_MAX_SEC"), 30.0)
    # Prevent misconfigured max < initial from inverting exponential backoff.
    if backoff_max < backoff_initial:
        backoff_max = backoff_initial

    return DatabaseSettings(
        enabled=enabled,
        allow_simulator=allow_simulator,
        dsn=dsn,
        connect_timeout_sec=_parse_positive_float(get_var("CREWVISION_DB_CONNECT_TIMEOUT_SEC"), 3.0),
        batch_size=_parse_positive_int(get_var("CREWVISION_DB_BATCH_SIZE"), 50),
        poll_interval_sec=_parse_positive_float(get_var("CREWVISION_DB_POLL_INTERVAL_SEC"), 0.1),
        backoff_initial_sec=backoff_initial,
        backoff_max_sec=backoff_max,
    )


def masked_dsn(dsn: str) -> str:
    """Return `dsn` with any embedded password replaced by `***` for safe logging (NFR-S3).

    Supports standard `postgresql://` URIs. If a keyword/value libpq conninfo
    string is supplied, redacts any `password=...` token instead.
    """
    if "://" not in dsn:
        parts = []
        for token in dsn.split():
            if token.lower().startswith("password="):
                parts.append("password=***")
            else:
                parts.append(token)
        return " ".join(parts)

    split = urlsplit(dsn)
    if split.password is None:
        return dsn

    user = split.username or ""
    host = split.hostname or ""
    # Preserve IPv6 literal brackets if present in hostname.
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_part = f":{split.port}" if split.port is not None else ""
    auth_part = f"{user}:***@" if user or split.password is not None else ""
    netloc = f"{auth_part}{host}{port_part}"
    return urlunsplit((split.scheme, netloc, split.path, split.query, split.fragment))
