"""Multithreaded, per-zone computer-vision producer for CrewVision.

Camera decoding and GPU inference are separated. Each zone keeps only its
newest frame; one coordinated producer shares a detector, schedules zones
fairly, runs per-zone CPU tracking, and resolves permanent staff identity for
due confirmed tracks. Table occupancy is intentionally downstream in the
application layer.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import math
import os
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Hashable, Mapping, Optional, Sequence

import cv2
import numpy as np

if __package__:
    from .callbacks import identify_staff as default_identify_staff
    from .contracts import (
        Detection,
        StaffIdentifier,
        StaffIdentificationRequest,
        StaffObservation,
        TrackedPerson,
    )
    from .detector import PersonDetector, RFDetrNanoDetector
    from .identity import IdentitySnapshot, ReIDPolicy, StaffIdentityResolver
    from .reid import OSNetEmbedder, OSNetStaffIdentifier, StaffGallery
    from .tracker import TrackMatch, ZoneTracker
    from .vision_objects import Scene, VPerson, VStaff
else:
    from callbacks import identify_staff as default_identify_staff
    from contracts import (
        Detection,
        StaffIdentifier,
        StaffIdentificationRequest,
        StaffObservation,
        TrackedPerson,
    )
    from detector import PersonDetector, RFDetrNanoDetector
    from identity import IdentitySnapshot, ReIDPolicy, StaffIdentityResolver
    from reid import OSNetEmbedder, OSNetStaffIdentifier, StaffGallery
    from tracker import TrackMatch, ZoneTracker
    from vision_objects import Scene, VPerson, VStaff


LOGGER = logging.getLogger(__name__)
_SHUTDOWN_SENTINEL = object()
_SUPPORTED_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://", "file://")


@dataclass
class _ZoneState:
    zone_id: Hashable
    stream: str | int
    frame_region: tuple[float, float, float, float]
    tracker: ZoneTracker = field(init=False)

    latest_frame: Optional[np.ndarray] = None
    latest_timestamp: Optional[float] = None
    latest_sequence: int = 0
    stream_epoch: int = 0  # bumped by capture after a stream outage
    tracked_epoch: int = 0  # epoch the tracker state belongs to
    processed_sequence: int = 0
    latest_lock: threading.Lock = field(default_factory=threading.Lock)

    next_due: float = 0.0
    capture_thread: Optional[threading.Thread] = None

    def __post_init__(self) -> None:
        self.tracker = ZoneTracker(zone_id=self.zone_id)


@dataclass(frozen=True)
class _PendingFrame:
    frame: np.ndarray
    timestamp: float
    sequence: int
    epoch: int = 0


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _region_xywh(value: object, name: str, *, allow_zero_origin: bool = True) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        raise ValueError(f"{name} must contain [x, y, width, height]")
    numbers = tuple(_finite_number(item, name) for item in value)
    x, y, width, height = numbers
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"{name} width and height must be positive")
    if not allow_zero_origin and (x < 0.0 or y < 0.0):
        raise ValueError(f"{name} x and y must be non-negative")
    if x < 0.0 or y < 0.0:
        raise ValueError(f"{name} x and y must be non-negative")
    return numbers


def _read_config(config_path: str | os.PathLike[str]) -> dict[str, object]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as config_file:
        value = json.load(config_file)
    if not isinstance(value, dict):
        raise ValueError("configuration root must be a JSON object")
    return value


def _stream_url(zone: Mapping[str, object], config: Mapping[str, object]) -> str | int:
    raw_stream = zone.get("stream")
    if isinstance(raw_stream, int) and not isinstance(raw_stream, bool):
        return raw_stream
    stream = str(raw_stream if raw_stream is not None else "").strip()
    if not stream:
        raise ValueError(f"zone {zone.get('zone_id')!r} requires stream")
    if stream.lower().startswith(_SUPPORTED_SCHEMES):
        return stream
    if stream.isdigit():
        return int(stream)

    camera_ip = str(zone.get("camera_ip") or "").strip()
    if not camera_ip:
        return stream
    if camera_ip.lower().startswith(_SUPPORTED_SCHEMES):
        return camera_ip
    camera_port = int(_finite_number(zone.get("camera_port", 554), "camera_port"))
    username = str(config.get("username") or "")
    password = str(config.get("password") or "")
    authentication = ""
    if username:
        username_encoded = urllib.parse.quote(username, safe="")
        password_encoded = urllib.parse.quote(password, safe="")
        authentication = username_encoded
        if password:
            authentication += f":{password_encoded}"
        authentication += "@"
    stream_path = stream.lstrip("/")
    return f"rtsp://{authentication}{camera_ip}:{camera_port}/{stream_path}"


def _clip_box(box: Sequence[float], frame_width: int, frame_height: int) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError("bbox must contain four coordinates")
    x1, y1, x2, y2 = (float(value) for value in box)
    x1 = max(0.0, min(float(frame_width), x1))
    y1 = max(0.0, min(float(frame_height), y1))
    x2 = max(0.0, min(float(frame_width), x2))
    y2 = max(0.0, min(float(frame_height), y2))
    return (x1, y1, x2, y2)


def _crop_xyxy(frame: np.ndarray, box: Sequence[float]) -> np.ndarray:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(box, frame_width, frame_height)
    left = max(0, min(frame_width, int(math.floor(x1))))
    top = max(0, min(frame_height, int(math.floor(y1))))
    right = max(0, min(frame_width, int(math.ceil(x2))))
    bottom = max(0, min(frame_height, int(math.ceil(y2))))
    if right <= left or bottom <= top:
        return np.empty((0, 0, frame.shape[2] if frame.ndim == 3 else 1), dtype=frame.dtype)
    return frame[top:bottom, left:right].copy()


def _crop_region(frame: np.ndarray, region: Sequence[float]) -> tuple[np.ndarray, int, int]:
    x, y, width, height = region
    frame_height, frame_width = frame.shape[:2]
    left = max(0, min(frame_width, int(math.floor(x))))
    top = max(0, min(frame_height, int(math.floor(y))))
    right = max(0, min(frame_width, int(math.ceil(x + width))))
    bottom = max(0, min(frame_height, int(math.ceil(y + height))))
    if right <= left or bottom <= top:
        return (
            np.empty((0, 0, frame.shape[2] if frame.ndim == 3 else 1), dtype=frame.dtype),
            left,
            top,
        )
    return frame[top:bottom, left:right].copy(), left, top


class VisionEngine:
    """Produce one :class:`Scene` per observed frame per independent zone."""

    def __init__(
        self,
        config_path: str | os.PathLike[str] = "vision/config.json",
        buffer_limit: int = 500,
        *,
        detector: Optional[PersonDetector] = None,
        identify_staff: Optional[StaffIdentifier] = None,
    ) -> None:
        if isinstance(buffer_limit, bool) or not isinstance(buffer_limit, int):
            raise ValueError("buffer_limit must be an integer")
        if buffer_limit < 1:
            raise ValueError("buffer_limit must be at least one; output buffer is bounded")

        self.config_path = Path(config_path)
        self.buffer_limit = buffer_limit
        self.scenes_queue: asyncio.Queue[Scene | object] = asyncio.Queue(
            maxsize=buffer_limit
        )
        self._scene_queue_lock = threading.RLock()
        self._scene_loop: Optional[asyncio.AbstractEventLoop] = None
        self._preloop_scenes: deque[Scene | object] = deque()
        self._scheduled_scene_enqueues = 0

        self._config = _read_config(config_path)

        # There is at most 5 FPS per zone. A lower value may be configured;
        # higher values are clamped to the required cap.
        target_fps = _finite_number(self._config.get("target_fps", 5.0), "target_fps")
        if target_fps <= 0.0:
            raise ValueError("target_fps must be positive")
        self.target_fps = min(5.0, target_fps)
        self.frame_interval = 1.0 / self.target_fps

        self._tracking_low_threshold = _finite_number(
            self._config.get("tracking_low_threshold", 0.1),
            "tracking_low_threshold",
        )
        self._tracking_high_threshold = _finite_number(
            self._config.get(
                "tracking_high_threshold",
                self._config.get("confidence_threshold", 0.5),
            ),
            "tracking_high_threshold",
        )
        if not 0.0 <= self._tracking_low_threshold <= self._tracking_high_threshold <= 1.0:
            raise ValueError("require 0 <= tracking_low_threshold <= tracking_high_threshold <= 1")

        self._matching_threshold = _finite_number(
            self._config.get("matching_threshold", 0.65), "matching_threshold"
        )
        self._lost_seconds = _finite_number(
            self._config.get("lost_seconds", 1.5), "lost_seconds"
        )
        self._min_hits = int(self._config.get("min_hits", 2))

        raw_reid = self._config.get("reid", {})
        if raw_reid is None:
            raw_reid = {}
        if not isinstance(raw_reid, Mapping):
            raise ValueError("reid config must be a JSON object")
        self._raw_reid_config = dict(raw_reid)

        def reid_float(name: str, default: float) -> float:
            return _finite_number(
                self._raw_reid_config.get(name, default), f"reid.{name}"
            )

        def reid_int(name: str, default: int) -> int:
            value = self._raw_reid_config.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"reid.{name} must be an integer")
            return int(value)

        legacy_unknown_interval = _finite_number(
            self._config.get("reid_interval_seconds", 1.0),
            "reid_interval_seconds",
        )
        self._reid_policy = ReIDPolicy(
            acquisition_interval_seconds=reid_float(
                "acquisition_interval_seconds", 0.25
            ),
            unknown_interval_seconds=reid_float(
                "unknown_interval_seconds", legacy_unknown_interval
            ),
            known_refresh_interval_seconds=reid_float(
                "known_refresh_interval_seconds", 3.0
            ),
            nonstaff_interval_seconds=reid_float(
                "nonstaff_interval_seconds", 15.0
            ),
            indeterminate_retry_seconds=reid_float(
                "indeterminate_retry_seconds", 0.5
            ),
            failure_backoff_seconds=reid_float("failure_backoff_seconds", 2.0),
            max_backoff_seconds=reid_float("max_backoff_seconds", 10.0),
            confirm_matches=reid_int("confirm_matches", 2),
            confirm_window_seconds=reid_float("confirm_window_seconds", 2.0),
            switch_matches=reid_int("switch_matches", 3),
            clear_no_matches=reid_int("clear_no_matches", 3),
            nonstaff_no_matches=reid_int("nonstaff_no_matches", 3),
            assignment_grace_seconds=reid_float("assignment_grace_seconds", 2.0),
        )
        # Retained for compatibility with older configuration/tests. New
        # scheduling uses the policy above rather than one interval for all
        # identity states.
        self._reid_interval_seconds = self._reid_policy.unknown_interval_seconds
        self._identity_resolver = StaffIdentityResolver(self._reid_policy)
        self._max_reid_crops_per_frame = reid_int("max_crops_per_frame", 0)
        if self._max_reid_crops_per_frame < 0:
            raise ValueError("reid.max_crops_per_frame must be non-negative")

        if identify_staff is not None:
            self._identify_staff = identify_staff
            self._reid_enabled = True
        else:
            self._reid_enabled = bool(self._raw_reid_config.get("enabled", False))
            if self._reid_enabled:
                self._identify_staff = self._build_osnet_identifier()
            else:
                self._identify_staff = default_identify_staff

        self._zones = self._load_zones()
        self._apply_tracker_configuration()

        if detector is not None:
            self._detector = detector
        else:
            self._detector = RFDetrNanoDetector(
                model_path=(
                    str(self._config["model_path"])
                    if self._config.get("model_path")
                    else None
                ),
                confidence_threshold=self._tracking_low_threshold,
                person_class_id=int(self._config.get("person_class_id", 1)),
                person_class_name=str(self._config.get("person_class_name", "person")),
                device=str(self._config.get("device", "cuda")),
            )

        self._stop = threading.Event()
        self._unpaused = threading.Event()
        self._unpaused.set()
        self._lifecycle_lock = threading.RLock()
        self._started = False
        self._closed = False
        self._producer: Optional[threading.Thread] = None
        self._capture_threads: list[threading.Thread] = []
        self._track_id_counter = itertools.count(1)
        self._track_id_lock = threading.Lock()

    def _build_osnet_identifier(self) -> OSNetStaffIdentifier:
        raw = self._raw_reid_config

        def reid_float(name: str, default: float) -> float:
            return _finite_number(raw.get(name, default), f"reid.{name}")

        batch_size = raw.get("batch_size", 16)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("reid.batch_size must be an integer")

        model_name = str(raw.get("model_name", "osnet_x1_0"))
        model_path_value = raw.get("model_path")
        model_path = str(model_path_value) if model_path_value else None
        embedder = OSNetEmbedder(
            model_name=model_name,
            model_path=model_path,
            device=str(raw.get("device", self._config.get("device", "cuda"))),
            batch_size=batch_size,
        )

        gallery_path_value = raw.get("gallery_path")
        if gallery_path_value:
            gallery = StaffGallery.from_json(str(gallery_path_value))
        else:
            gallery = StaffGallery.empty(
                model_id=embedder.model_name,
                preprocessing_version=embedder.preprocessing_version,
            )

        identifier = OSNetStaffIdentifier(
            embedder,
            gallery,
            model_id=str(raw.get("model_id", model_name)),
            preprocessing_version=str(
                raw.get(
                    "preprocessing_version", embedder.preprocessing_version
                )
            ),
            match_threshold=reid_float("match_threshold", 0.50),
            margin_threshold=reid_float("margin_threshold", 0.05),
            global_fallback_penalty=reid_float(
                "global_fallback_penalty", 0.03
            ),
            min_crop_height=int(raw.get("min_crop_height", 64)),
            min_crop_width=int(raw.get("min_crop_width", 28)),
            min_detection_confidence=reid_float(
                "min_detection_confidence", 0.35
            ),
        )
        # Fail fast on an enabled but incompatible/missing model artifact.
        embedder.warmup()
        return identifier

    def _load_zones(self) -> list[_ZoneState]:
        raw_zones = self._config.get("zones", [])
        if not isinstance(raw_zones, Sequence) or isinstance(raw_zones, (str, bytes)):
            raise ValueError("zones must be a list")
        zones: list[_ZoneState] = []
        seen_ids: set[Hashable] = set()
        for index, raw_zone in enumerate(raw_zones):
            if not isinstance(raw_zone, Mapping):
                raise ValueError("each zone must be a JSON object")
            zone_id_value = raw_zone.get("zone_id", index)
            if isinstance(zone_id_value, bool) or not isinstance(zone_id_value, (str, int)):
                raise ValueError("zone_id must be a string or integer")
            zone_id = zone_id_value
            if zone_id in seen_ids:
                raise ValueError(f"duplicate zone_id {zone_id!r}")
            seen_ids.add(zone_id)
            frame_region_value = raw_zone.get("frame_region")
            if frame_region_value is None:
                raise ValueError(f"zone {zone_id!r} requires frame_region [x, y, width, height]")
            frame_region = _region_xywh(
                frame_region_value, f"zone {zone_id!r} frame_region"
            )
            zones.append(
                _ZoneState(
                    zone_id=zone_id,
                    stream=_stream_url(raw_zone, self._config),
                    frame_region=frame_region,
                )
            )
        return zones

    def _apply_tracker_configuration(self) -> None:
        for zone in self._zones:
            zone.tracker = ZoneTracker(
                zone_id=zone.zone_id,
                id_factory=self._allocate_track_id,
                high_threshold=self._tracking_high_threshold,
                low_threshold=self._tracking_low_threshold,
                matching_threshold=self._matching_threshold,
                lost_seconds=self._lost_seconds,
                min_hits=self._min_hits,
            )

    def _allocate_track_id(self) -> int:
        # The coordinated producer normally supplies IDs, but the lock keeps
        # independently tested trackers safe and IDs are never reused.
        with self._track_id_lock:
            return next(self._track_id_counter)

    def _reset_tracking(self) -> None:
        for zone in self._zones:
            zone.tracker.reset()
            zone.next_due = time.monotonic()
        # Track identity state is ephemeral. The OSNet model/gallery injected
        # into the engine deliberately survives pause/resume and reconnects
        # replacement tracks through the permanent staff_id values.
        self._identity_resolver.reset()

    def _clear_pending_frames(self) -> None:
        for zone in self._zones:
            with zone.latest_lock:
                zone.latest_frame = None
                zone.latest_timestamp = None
                # Skip a frame already sitting in this zone's latest slot.
                zone.processed_sequence = zone.latest_sequence

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("cannot restart a closed VisionEngine")
            if self._started:
                return
            self._started = True
            self._stop.clear()
            self._clear_pending_frames()
            self._reset_tracking()

            for zone in self._zones:
                thread = threading.Thread(
                    target=self._capture_zone,
                    args=(zone,),
                    name=f"vision-capture-{zone.zone_id}",
                    daemon=True,
                )
                zone.capture_thread = thread
                self._capture_threads.append(thread)
                thread.start()

            self._producer = threading.Thread(
                target=self._producer_loop,
                name="vision-inference-producer",
                daemon=True,
            )
            self._producer.start()

    async def create_stream(self):
        """Async producer-consumer iterator over bounded per-zone scenes."""

        if self._closed:
            return

        self._register_scene_loop(asyncio.get_running_loop())
        self.start()

        while not self._stop.is_set():
            scene = await self.scenes_queue.get()
            if scene is _SHUTDOWN_SENTINEL:
                break
            yield scene

    def reload_staff_gallery(self, gallery_path: str | os.PathLike[str]):
        """Atomically publish a new gallery and refresh affected identities.

        The injected/configured identifier must expose ``reload_gallery``;
        the production ``OSNetStaffIdentifier`` does. Removed employees are
        cleared from committed track identities immediately, and settled
        non-staff tracks are requeued so newly enrolled templates can match.
        """

        reload_gallery = getattr(self._identify_staff, "reload_gallery", None)
        if not callable(reload_gallery):
            raise RuntimeError(
                "the configured staff identifier does not support gallery reload"
            )
        current_gallery = getattr(self._identify_staff, "gallery", None)
        old_staff_ids = set(getattr(current_gallery, "staff_ids", ()) or ())
        gallery = reload_gallery(gallery_path)
        new_staff_ids = set(getattr(gallery, "staff_ids", ()) or ())
        timestamp = time.time()
        for staff_id in sorted(old_staff_ids - new_staff_ids):
            self._identity_resolver.invalidate_staff_id(staff_id, timestamp)
        self._identity_resolver.requeue_nonstaff(timestamp)
        return gallery

    def pause_streaming(self) -> None:
        """Stop new inference/scene production and release paused cameras."""

        if self._closed:
            return
        self._unpaused.clear()
        self._clear_pending_frames()

    def resume_streaming(self) -> None:
        """Discard stale input, reset tracking timing, and resume processing."""

        if self._closed:
            return
        self._clear_pending_frames()
        self._reset_tracking()
        self._unpaused.set()

    def get_buffer_capacity(self) -> int:
        """Return remaining bounded scene-queue capacity.

        Scenes can be in three places: the async queue, callback jobs that are
        already scheduled for the event loop but have not run yet, and the
        pre-loop fallback used when ``start()`` runs before ``create_stream()``.
        """

        with self._scene_queue_lock:
            pending_scenes = (
                self.scenes_queue.qsize()
                + self._scheduled_scene_enqueues
                + len(self._preloop_scenes)
            )
        return max(0, self.buffer_limit - pending_scenes)

    def _register_scene_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the producer-to-consumer bridge to an asyncio event loop."""

        with self._scene_queue_lock:
            if self._scene_loop is not None and self._scene_loop is not loop:
                raise RuntimeError(
                    "VisionEngine scene streaming is bound to one event loop"
                )
            self._scene_loop = loop
            buffered_scenes = tuple(self._preloop_scenes)
            self._preloop_scenes.clear()

        # This method is called from the event loop that owns the queue, so
        # drained items can be inserted directly without another hop.
        for buffered_scene in buffered_scenes:
            self._enqueue_scene_on_loop(buffered_scene)

    def _emit(self, item: Scene | object) -> None:
        """Enqueue a scene or sentinel from an engine worker thread.

        ``asyncio.Queue`` is not thread-safe, so enqueues are scheduled on its
        owning event loop with ``call_soon_threadsafe``. If the loop is not yet
        available, scenes are stored in a bounded fallback until it is.
        """

        with self._scene_queue_lock:
            loop = self._scene_loop
            if loop is not None and loop.is_closed():
                self._scene_loop = None
                loop = None

            if loop is not None:
                self._scheduled_scene_enqueues += 1
                try:
                    loop.call_soon_threadsafe(self._enqueue_scene_on_loop, item)
                    return
                except RuntimeError:
                    # The loop closed between the check and the callback.
                    self._scheduled_scene_enqueues -= 1
                    self._scene_loop = None

            if len(self._preloop_scenes) >= self.buffer_limit:
                self._preloop_scenes.popleft()
            self._preloop_scenes.append(item)

    def _enqueue_scene_on_loop(self, item: Scene | object) -> None:
        """Insert a scene on the event loop, dropping the oldest when full."""

        while self.scenes_queue.full():
            try:
                self.scenes_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        self.scenes_queue.put_nowait(item)
        with self._scene_queue_lock:
            self._scheduled_scene_enqueues = max(
                0, self._scheduled_scene_enqueues - 1
            )

    def _capture_zone(self, zone: _ZoneState) -> None:
        capture: Optional[cv2.VideoCapture] = None
        reconnect_delay = 1.0
        try:
            while not self._stop.is_set():
                if not self._unpaused.is_set():
                    if capture is not None:
                        capture.release()
                        capture = None
                    self._stop.wait(0.1)
                    continue

                if capture is None:
                    capture = self._open_capture(zone.stream)
                    if capture is None:
                        self._stop.wait(reconnect_delay)
                        reconnect_delay = min(10.0, reconnect_delay * 2.0)
                        continue
                    reconnect_delay = 1.0

                try:
                    ok, frame = capture.read()
                except cv2.error:
                    LOGGER.exception("Camera read failed for zone %r", zone.zone_id)
                    ok, frame = False, None

                if self._stop.is_set():
                    break
                if not self._unpaused.is_set():
                    continue
                if not ok or frame is None or frame.size == 0:
                    LOGGER.warning("Reconnecting zone %r after failed frame", zone.zone_id)
                    capture.release()
                    capture = None
                    self._stop.wait(reconnect_delay)
                    reconnect_delay = min(10.0, reconnect_delay * 2.0)
                    continue

                reconnect_delay = 1.0
                owned_frame = frame.copy()
                captured_at = time.time()
                self._publish_frame(zone, owned_frame, captured_at)
        finally:
            if capture is not None:
                capture.release()

    def _publish_frame(
        self, zone: _ZoneState, frame: np.ndarray, captured_at: float
    ) -> None:
        """Store the newest frame and note any outage in the stream itself."""

        with zone.latest_lock:
            previous = zone.latest_timestamp
            if previous is not None and captured_at - previous > self._lost_seconds:
                zone.stream_epoch += 1
            zone.latest_sequence += 1
            zone.latest_frame = frame
            zone.latest_timestamp = captured_at

    @staticmethod
    def _open_capture(stream: str | int) -> Optional[cv2.VideoCapture]:
        if isinstance(stream, int):
            cap = cv2.VideoCapture(stream)
        else:
            cap = cv2.VideoCapture(stream, cv2.CAP_FFMPEG)
        # Ask OpenCV/FFmpeg not to retain a queue of obsolete RTSP frames.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        for property_name, milliseconds in (
            ("CAP_PROP_OPEN_TIMEOUT_MSEC", 3000),
            ("CAP_PROP_READ_TIMEOUT_MSEC", 3000),
        ):
            property_id = getattr(cv2, property_name, None)
            if property_id is not None:
                try:
                    cap.set(property_id, milliseconds)
                except cv2.error:
                    pass
        if not cap.isOpened():
            LOGGER.warning("Unable to open camera stream; will retry")
            cap.release()
            return None
        return cap

    def _take_latest(self, zone: _ZoneState) -> Optional[_PendingFrame]:
        with zone.latest_lock:
            if zone.latest_frame is None or zone.latest_timestamp is None:
                return None
            if zone.latest_sequence == zone.processed_sequence:
                return None
            sequence = zone.latest_sequence
            zone.processed_sequence = sequence
            # Capture replaces rather than mutates arrays. It is safe to retain
            # this immutable-in-practice frame while holding no lock.
            frame = zone.latest_frame
            captured_at = zone.latest_timestamp
            epoch = zone.stream_epoch
        return _PendingFrame(
            frame=frame, timestamp=captured_at, sequence=sequence, epoch=epoch
        )

    def _producer_loop(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._unpaused.is_set():
                    self._stop.wait(0.05)
                    continue
                if not self._zones:
                    self._stop.wait(0.1)
                    continue

                now = time.monotonic()
                due_zones = [zone for zone in self._zones if zone.next_due <= now]
                if not due_zones:
                    next_due = min(zone.next_due for zone in self._zones)
                    delay = max(0.001, min(0.05, next_due - now))
                    self._stop.wait(delay)
                    continue

                # Smallest next_due gives round-robin-style fairness. No zone
                # can accumulate more than one pending frame or starve another
                # zone by queueing additional work.
                zone = min(due_zones, key=lambda item: item.next_due)
                pending = self._take_latest(zone)
                zone.next_due = time.monotonic() + self.frame_interval
                if pending is None:
                    continue
                if not self._unpaused.is_set():
                    continue

                try:
                    scene = self._process_zone(zone, pending)
                except Exception:
                    # A broken zone/callback must not emit false empty results
                    # or permanently kill other cameras. No scene is emitted
                    # for work that could not be completed accurately.
                    LOGGER.exception("Inference failed for zone %r; dropping frame", zone.zone_id)
                    continue
                if self._stop.is_set() or not self._unpaused.is_set():
                    continue
                self._emit(scene)
        except Exception:
            LOGGER.exception("Vision inference producer terminated")

    def _process_zone(self, zone: _ZoneState, pending: _PendingFrame) -> Scene:
        full_frame = pending.frame
        if full_frame.ndim != 3 or full_frame.size == 0:
            raise ValueError("camera frames must be non-empty BGR images")
        frame_height, frame_width = full_frame.shape[:2]
        timestamp = float(pending.timestamp)

        crop, offset_x, offset_y = _crop_region(full_frame, zone.frame_region)
        raw_detections: Sequence[Detection] = [] if crop.size == 0 else self._detector.detect(crop)
        detections: list[Detection] = []
        for raw_detection in raw_detections or []:
            confidence = float(raw_detection.confidence)
            if not math.isfinite(confidence):
                continue
            local_box = tuple(float(value) for value in raw_detection.bbox)
            if not all(math.isfinite(value) for value in local_box):
                continue
            full_box = (
                local_box[0] + offset_x,
                local_box[1] + offset_y,
                local_box[2] + offset_x,
                local_box[3] + offset_y,
            )
            full_box = _clip_box(full_box, frame_width, frame_height)
            if full_box[2] <= full_box[0] or full_box[3] <= full_box[1]:
                continue
            detections.append(Detection(bbox=full_box, confidence=confidence))

        if pending.epoch != zone.tracked_epoch:
            zone.tracker.reset()
            zone.tracked_epoch = pending.epoch
        matches: list[TrackMatch] = zone.tracker.update(detections, timestamp)
        people = self._build_tracked_people(
            zone, frame_width, frame_height, matches, timestamp
        )
        for person in people:
            snapshot = self._identity_resolver.touch(
                zone.zone_id, person.track_id, timestamp
            )
            person.previous_staff_id = snapshot.previous_staff_id
            self._apply_identity_snapshot(person, snapshot)
            person.identification_due = bool(
                self._reid_enabled
                and self._identity_resolver.is_due(
                    zone.zone_id, person.track_id, timestamp
                )
            )

        due_people = [person for person in people if person.identification_due]
        if due_people:
            def priority(person: TrackedPerson) -> tuple[int, float, int]:
                if person.identity_state == "unknown":
                    rank = 0
                elif person.identity_state == "staff":
                    rank = 1
                else:
                    rank = 2
                return rank, float(person.first_seen), int(person.track_id)

            selected_people = sorted(due_people, key=priority)
            if self._max_reid_crops_per_frame > 0:
                selected_people = selected_people[: self._max_reid_crops_per_frame]

            # Crops are materialized only for tracks actually submitted to
            # ReID. Non-due tracks retain their resolver-committed identity.
            for person in selected_people:
                person.crop = _crop_xyxy(full_frame, person.bbox)
                person.crop_color = "BGR"
                person.bbox_format = "xyxy"
                if person.crop is not None:
                    person.crop.flags.writeable = False

            request = StaffIdentificationRequest(
                zone_id=zone.zone_id,
                timestamp=timestamp,
                people=selected_people,
            )
            try:
                raw_results = self._identify_staff(request)
            except Exception:
                # ReID is best-effort identity evidence, not a prerequisite
                # for a valid person scene. Retain committed identities and
                # retry selected tracks with resolver backoff.
                LOGGER.exception(
                    "Staff identification failed for zone %r; retaining cached identities",
                    zone.zone_id,
                )
                for person in selected_people:
                    self._identity_resolver.record_failure(
                        zone.zone_id, person.track_id, timestamp
                    )
            else:
                observations = self._coerce_staff_observations(
                    raw_results, selected_people
                )
                self._identity_resolver.apply_observations(
                    zone.zone_id,
                    timestamp,
                    observations,
                    [person.track_id for person in selected_people],
                )

            for person in selected_people:
                person.identification_due = False

        for person in people:
            snapshot = self._identity_resolver.snapshot(
                zone.zone_id, person.track_id
            )
            self._apply_identity_snapshot(person, snapshot)

        scene_objects: list[VPerson] = []
        for person in people:
            coordinates, dimensions = _vision_geometry(
                person.bbox, frame_width, frame_height
            )
            if person.staff_id is not None and person.identity_state == "staff":
                scene_objects.append(
                    VStaff(
                        coordinates=coordinates,
                        dimensions=dimensions,
                        track_id=person.track_id,
                        staff_id=person.staff_id,
                        identity_updated_at=person.identity_updated_at,
                        confidence=person.confidence,
                    )
                )
            else:
                scene_objects.append(
                    VPerson(
                        coordinates=coordinates,
                        dimensions=dimensions,
                        track_id=person.track_id,
                        identity_state=person.identity_state,
                        identity_updated_at=person.identity_updated_at,
                        confidence=person.confidence,
                    )
                )

        self._prune_identity_state(zone, timestamp)
        return Scene(
            zone_id=zone.zone_id,
            timestamp=timestamp,
            detected_objects=scene_objects,
        )

    @staticmethod
    def _apply_identity_snapshot(
        person: TrackedPerson, snapshot: IdentitySnapshot
    ) -> None:
        person.staff_id = snapshot.staff_id
        person.identity_state = snapshot.identity_state
        person.identity_updated_at = snapshot.last_decision_at
        person.last_identified_at = snapshot.last_decision_at

    @staticmethod
    def _coerce_staff_observations(
        raw_results: object, requested_people: Sequence[TrackedPerson]
    ) -> list[StaffObservation]:
        """Normalize identifier results without failing the whole scene."""

        requested_ids = {int(person.track_id) for person in requested_people}

        if raw_results is None:
            return [
                StaffObservation(track_id=track_id, decision="indeterminate")
                for track_id in requested_ids
            ]

        if isinstance(raw_results, Mapping):
            observations: list[StaffObservation] = []
            for person in requested_people:
                track_id = int(person.track_id)
                if track_id not in raw_results:
                    observations.append(
                        StaffObservation(track_id=track_id, decision="indeterminate")
                    )
                    continue
                value = raw_results[track_id]
                if value is None:
                    observations.append(
                        StaffObservation(track_id=track_id, decision="no_match")
                    )
                elif isinstance(value, str) and value.strip():
                    observations.append(
                        StaffObservation(
                            track_id=track_id,
                            decision="match",
                            staff_id=value.strip(),
                        )
                    )
                else:
                    LOGGER.warning(
                        "Ignoring invalid staff identifier result for track %r: %r",
                        track_id,
                        value,
                    )
                    observations.append(
                        StaffObservation(track_id=track_id, decision="indeterminate")
                    )
            return observations

        if isinstance(raw_results, Sequence) and not isinstance(
            raw_results, (str, bytes)
        ):
            observations = []
            for item in raw_results:
                if not isinstance(item, StaffObservation):
                    LOGGER.warning("Ignoring non-StaffObservation ReID result: %r", item)
                    continue
                track_id = int(item.track_id)
                if track_id not in requested_ids:
                    continue
                if item.decision == "match":
                    if isinstance(item.staff_id, str) and item.staff_id.strip():
                        observations.append(
                            StaffObservation(
                                track_id=track_id,
                                decision="match",
                                staff_id=item.staff_id.strip(),
                                similarity=item.similarity,
                                runner_up_similarity=item.runner_up_similarity,
                                gallery_revision=item.gallery_revision,
                            )
                        )
                    else:
                        LOGGER.warning(
                            "Ignoring match observation without staff_id for track %r",
                            track_id,
                        )
                        observations.append(
                            StaffObservation(track_id=track_id, decision="indeterminate")
                        )
                elif item.decision in {"no_match", "indeterminate"}:
                    observations.append(
                        StaffObservation(
                            track_id=track_id,
                            decision=item.decision,
                            similarity=item.similarity,
                            runner_up_similarity=item.runner_up_similarity,
                            gallery_revision=item.gallery_revision,
                        )
                    )
                else:
                    LOGGER.warning(
                        "Ignoring ReID observation with invalid decision %r",
                        item.decision,
                    )
                    observations.append(
                        StaffObservation(track_id=track_id, decision="indeterminate")
                    )
            return observations

        LOGGER.warning("Ignoring invalid staff identifier result type: %r", type(raw_results))
        return [
            StaffObservation(track_id=track_id, decision="indeterminate")
            for track_id in requested_ids
        ]

    def _build_tracked_people(
        self,
        zone: _ZoneState,
        frame_width: int,
        frame_height: int,
        matches: Sequence[TrackMatch],
        timestamp: float,
    ) -> list[TrackedPerson]:
        del zone, timestamp
        people: list[TrackedPerson] = []
        for match in matches:
            bbox = _clip_box(match.bbox, frame_width, frame_height)
            people.append(
                TrackedPerson(
                    track_id=match.track_id,
                    bbox=bbox,
                    confidence=match.confidence,
                    # Crops are intentionally materialized later, only for
                    # tracks selected by the ReID scheduler for this frame.
                    crop=None,
                    first_seen=match.first_seen,
                    last_seen=match.last_seen,
                    hit_count=match.hit_count,
                    track_age=match.track_age,
                    track_length=match.hit_count,
                    previous_staff_id=None,
                    staff_id=None,
                    identity_state="unknown",
                    identity_updated_at=None,
                )
            )
        return people

    def _prune_identity_state(self, zone: _ZoneState, timestamp: float) -> None:
        retention = self._lost_seconds + self.frame_interval
        self._identity_resolver.prune(
            zone.zone_id,
            zone.tracker.known_track_ids,
            timestamp,
            retention,
        )

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            self._unpaused.set()
            self._clear_pending_frames()

            producer = self._producer
            if producer is not None and producer.is_alive():
                if threading.current_thread() is not producer:
                    producer.join(timeout=5.0)

            for capture_thread in self._capture_threads:
                if capture_thread.is_alive() and threading.current_thread() is not capture_thread:
                    capture_thread.join(timeout=3.0)
            self._emit(_SHUTDOWN_SENTINEL)

    def __enter__(self) -> "VisionEngine":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()


def _vision_geometry(
    bbox: Sequence[float], frame_width: int, frame_height: int
) -> tuple[list[float], list[float]]:
    x1, y1, x2, y2 = _clip_box(bbox, frame_width, frame_height)
    return [x1, y1], [max(0.0, x2 - x1), max(0.0, y2 - y1)]
