"""Non-blocking background PostgreSQL Silver-layer writer thread (APP-04).

Responsibility:
    Drains `CrewVisionMainWindow.silver_event_queue` off the PyQt6 UI thread,
    initializes schemas and startup crash recovery on connect (`NFR-R2`), syncs
    `vision/config.json` into `config.*`, and persists batches of events via
    `SilverEventPersistence` with exponential-backoff reconnects.

External Contracts:
    - Never blocks the GUI thread or raises uncaught exceptions to callers.
    - Guarantees credentials are masked in all logs via `masked_dsn()` (`NFR-S3`).
    - On connection failures, rolls back and restores unsaved events to the front
      of the bounded queue (respecting `maxlen`).
    - On individual malformed/constraint-failing events, isolates each event with
      a PostgreSQL `SAVEPOINT` so one bad event never stalls the rest of a batch.
"""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable

import psycopg

from db.config import DatabaseSettings, masked_dsn
from db.config_sync import sync_vision_config
from db.migrations import apply_migrations, run_startup_crash_recovery
from db.silver_persistence import SilverEventPersistence

logger = logging.getLogger(__name__)


class SilverEventWriter:
    """Daemon worker thread persisting live `cv_engine` Silver events to PostgreSQL."""

    def __init__(
        self,
        settings: DatabaseSettings,
        event_queue: deque[dict[str, Any]],
        config_path: str | Path | None = None,
        connect_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings
        self._queue = event_queue
        self._config_path = Path(config_path) if config_path is not None else None
        # Injectable connector keeps unit tests fast and independent of live sockets.
        self._connect_fn = connect_fn if connect_fn is not None else psycopg.connect
        self._persistence = SilverEventPersistence()

        self._stop_event = threading.Event()
        self._config_sync_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._conn: Any = None
        self._backoff_sec = settings.backoff_initial_sec
        self._initialized = False

        # Thread-safe telemetry snapshot read by tests/diagnostics.
        self._stats_lock = threading.Lock()
        self._connected = False
        self._persisted_events = 0
        self._skipped_events = 0
        self._failed_events = 0
        self._config_syncs = 0
        self._last_error: str | None = None

    def start(self) -> None:
        """Start the daemon background worker thread (idempotent if already running)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="crewvision-silver-writer",
            daemon=True,
        )
        self._thread.start()

    def request_config_sync(self) -> None:
        """Schedule an asynchronous `vision/config.json` -> `config.*` sync on the worker thread."""
        self._config_sync_event.set()

    def stop(self, timeout: float = 3.0) -> None:
        """Signal the worker to flush pending queued events (if connected), close DB, and join."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of writer health and counters."""
        with self._stats_lock:
            return {
                "connected": self._connected,
                "initialized": self._initialized,
                "persisted_events": self._persisted_events,
                "skipped_events": self._skipped_events,
                "failed_events": self._failed_events,
                "config_syncs": self._config_syncs,
                "last_error": self._last_error,
            }

    def _set_error(self, message: str | None) -> None:
        with self._stats_lock:
            self._last_error = message

    def _set_connected(self, connected: bool) -> None:
        with self._stats_lock:
            self._connected = connected

    def _add_counts(self, persisted: int = 0, skipped: int = 0, failed: int = 0) -> None:
        with self._stats_lock:
            self._persisted_events += persisted
            self._skipped_events += skipped
            self._failed_events += failed

    def _close_connection(self) -> None:
        conn = self._conn
        self._conn = None
        self._set_connected(False)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _ensure_connected(self) -> bool:
        """Open PostgreSQL connection and run startup handshake once per process lifetime."""
        if self._conn is not None and not getattr(self._conn, "closed", False):
            return True

        try:
            conn = self._connect_fn(
                self._settings.dsn,
                connect_timeout=int(max(1.0, self._settings.connect_timeout_sec)),
            )
            self._conn = conn
            self._set_connected(True)
            self._backoff_sec = self._settings.backoff_initial_sec

            if not self._initialized:
                apply_migrations(conn)
                sealed = run_startup_crash_recovery(conn)
                if any(sealed.values()):
                    logger.info("Startup crash recovery sealed orphaned Silver rows: %s", sealed)
                self._persistence.clear_fk_cache()
                if self._config_path is not None and self._config_path.is_file():
                    sync_vision_config(conn, self._config_path)
                    with self._stats_lock:
                        self._config_syncs += 1
                self._initialized = True
                self._config_sync_event.clear()
                logger.info("SilverEventWriter connected and initialized (%s)", masked_dsn(self._settings.dsn))
            else:
                self._persistence.clear_fk_cache()
                logger.info("SilverEventWriter reconnected (%s)", masked_dsn(self._settings.dsn))

            self._set_error(None)
            return True
        except Exception as exc:
            self._close_connection()
            msg = f"{type(exc).__name__}: {exc}"
            self._set_error(msg)
            logger.warning(
                "SilverEventWriter could not connect to %s (%s); retrying in %.1fs",
                masked_dsn(self._settings.dsn),
                msg,
                self._backoff_sec,
            )
            return False

    def _sync_config_if_requested(self) -> None:
        if not self._config_sync_event.is_set() or self._config_path is None:
            return
        if self._conn is None or not self._config_path.is_file():
            return
        self._config_sync_event.clear()
        try:
            sync_vision_config(self._conn, self._config_path)
            self._persistence.clear_fk_cache()
            with self._stats_lock:
                self._config_syncs += 1
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            self._set_error(f"{type(exc).__name__}: {exc}")
            self._config_sync_event.set()
            self._close_connection()
        except Exception as exc:
            self._rollback_quietly()
            self._set_error(f"{type(exc).__name__}: {exc}")
            logger.warning("Config sync failed: %s", exc)

    def _rollback_quietly(self) -> None:
        if self._conn is not None:
            try:
                self._conn.rollback()
            except Exception:
                pass

    def _pop_batch(self) -> list[dict[str, Any]]:
        """Pop up to `settings.batch_size` events from the left of the shared deque."""
        batch: list[dict[str, Any]] = []
        limit = self._settings.batch_size
        while len(batch) < limit:
            try:
                batch.append(self._queue.popleft())
            except IndexError:
                break
        return batch

    def _requeue_front(self, batch: list[dict[str, Any]]) -> None:
        """Restore unsaved events ahead of newer arrivals without exceeding `deque.maxlen`."""
        if not batch:
            return
        maxlen = self._queue.maxlen
        if maxlen is None:
            for item in reversed(batch):
                self._queue.appendleft(item)
            return

        # Keep the newest `maxlen` items so memory remains strictly bounded during outages.
        existing = list(self._queue)
        combined = batch + existing
        if len(combined) > maxlen:
            combined = combined[-maxlen:]
        self._queue.clear()
        self._queue.extend(combined)

    def _flush_batch(self, batch: list[dict[str, Any]]) -> bool:
        """Persist `batch` in one transaction with savepoint fallback for single bad events.

        Returns:
            `True` if the batch was processed (even if individual malformed events
            were isolated and counted under `failed_events`), or `False` if a
            connection failure occurred and `batch` was re-queued for retry.
        """
        if not batch or self._conn is None:
            return True

        state_snapshot = self._persistence.snapshot_state()
        persisted = 0
        skipped = 0
        try:
            with self._conn.cursor() as cur:
                for ev in batch:
                    if self._persistence.persist_event(cur, ev):
                        persisted += 1
                    else:
                        skipped += 1
            self._conn.commit()
            self._add_counts(persisted=persisted, skipped=skipped)
            return True
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            # Connection lost mid-batch: restore maps & re-queue entire batch for safe retry.
            self._rollback_quietly()
            self._persistence.restore_state(state_snapshot)
            self._requeue_front(batch)
            msg = f"{type(exc).__name__}: {exc}"
            self._set_error(msg)
            logger.warning("SilverEventWriter connection lost during batch (%s); will retry", msg)
            self._close_connection()
            return False
        except (psycopg.DatabaseError, ValueError, KeyError, TypeError) as exc:
            # Data/constraint error: roll back batch and replay event-by-event with SAVEPOINTs
            # so a single malformed payload never stalls valid events behind it.
            self._rollback_quietly()
            self._persistence.restore_state(state_snapshot)
            logger.warning("Batch failed (%s); isolating events with SAVEPOINTs", exc)
            return self._flush_batch_isolated(batch)

    def _flush_batch_isolated(self, batch: list[dict[str, Any]]) -> bool:
        """Retry each event in `batch` under its own SAVEPOINT so bad events are skipped safely."""
        persisted = 0
        skipped = 0
        failed = 0
        last_err: str | None = None
        batch_snapshot = self._persistence.snapshot_state()

        try:
            with self._conn.cursor() as cur:
                for idx, ev in enumerate(batch):
                    ev_snap = self._persistence.snapshot_state()
                    sp_name = f"cv_ev_{idx}"
                    try:
                        cur.execute(f"SAVEPOINT {sp_name}")
                        if self._persistence.persist_event(cur, ev):
                            persisted += 1
                        else:
                            skipped += 1
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                    except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                        self._rollback_quietly()
                        self._persistence.restore_state(batch_snapshot)
                        self._requeue_front(batch)
                        self._set_error(f"{type(exc).__name__}: {exc}")
                        self._close_connection()
                        return False
                    except Exception as exc:
                        cur.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        cur.execute(f"RELEASE SAVEPOINT {sp_name}")
                        self._persistence.restore_state(ev_snap)
                        failed += 1
                        last_err = f"{type(exc).__name__}: {exc}"
                        logger.warning(
                            "Dropped failing Silver event %r: %s",
                            ev.get("event_type"),
                            last_err,
                        )
            self._conn.commit()
            self._add_counts(persisted=persisted, skipped=skipped, failed=failed)
            if last_err is not None:
                self._set_error(last_err)
            return True
        except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
            self._rollback_quietly()
            self._persistence.restore_state(batch_snapshot)
            self._requeue_front(batch)
            self._set_error(f"{type(exc).__name__}: {exc}")
            self._close_connection()
            return False

    def _run(self) -> None:
        """Main worker loop: connect with backoff, sync config, drain queue, and flush on stop."""
        while not self._stop_event.is_set():
            if not self._ensure_connected():
                wait_sec = self._backoff_sec
                self._backoff_sec = min(self._backoff_sec * 2.0, self._settings.backoff_max_sec)
                self._stop_event.wait(wait_sec)
                continue

            self._sync_config_if_requested()
            batch = self._pop_batch()
            if not batch:
                self._stop_event.wait(self._settings.poll_interval_sec)
                continue

            if not self._flush_batch(batch):
                wait_sec = self._backoff_sec
                self._backoff_sec = min(self._backoff_sec * 2.0, self._settings.backoff_max_sec)
                self._stop_event.wait(wait_sec)

        # Best-effort final drain on graceful shutdown when PostgreSQL is already connected.
        if self._conn is not None and not getattr(self._conn, "closed", False):
            self._sync_config_if_requested()
            deadline = time.monotonic() + 1.5
            while self._queue and time.monotonic() < deadline:
                batch = self._pop_batch()
                if not batch or not self._flush_batch(batch):
                    break
        self._close_connection()
