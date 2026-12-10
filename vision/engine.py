"""Multithreaded, per-zone computer-vision producer for CrewVision.

Camera decoding and GPU inference are separated. Each zone keeps only its
newest frame; one coordinated producer shares a detector, schedules zones
fairly, runs per-zone CPU tracking, and performs the two external handoffs.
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
    from .callbacks import detect_table_occupancy as default_table_occupancy
    from .callbacks import detect_table_people as default_table_people
    from .callbacks import identify_staff as default_identify_staff
    from .contracts import (
        GENERAL_PERSON_SOURCE,
        TABLE_CROP_PERSON_SOURCE,
        Detection,
        StaffIdentifier,
        StaffIdentificationRequest,
        TableCrop,
        TableId,
        TableOccupancyDetector,
        TableOccupancyRequest,
        TablePeopleDetectionRequest,
        TablePeopleDetector,
        TableRegion,
        TrackedPerson,
    )
    from .detector import PersonDetector, RFDetrNanoDetector
    from .fusion import reconcile_detections
    from .tracker import TrackMatch, ZoneTracker
    from .vision_objects import Scene, VPerson, VStaff, VTable
else:
    from callbacks import detect_table_occupancy as default_table_occupancy
    from callbacks import detect_table_people as default_table_people
    from callbacks import identify_staff as default_identify_staff
    from contracts import (
        GENERAL_PERSON_SOURCE,
        TABLE_CROP_PERSON_SOURCE,
        Detection,
        StaffIdentifier,
        StaffIdentificationRequest,
        TableCrop,
        TableId,
        TableOccupancyDetector,
        TableOccupancyRequest,
        TablePeopleDetectionRequest,
        TablePeopleDetector,
        TableRegion,
        TrackedPerson,
    )
    from detector import PersonDetector, RFDetrNanoDetector
    from fusion import reconcile_detections
    from tracker import TrackMatch, ZoneTracker
    from vision_objects import Scene, VPerson, VStaff, VTable


LOGGER = logging.getLogger(__name__)
_SHUTDOWN_SENTINEL = object()
_SUPPORTED_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://", "file://")


@dataclass
class _IdentityCache:
    checked: bool = False
    staff_id: Optional[str] = None
    last_identified_at: Optional[float] = None
    last_seen: Optional[float] = None


@dataclass
class _ZoneState:
    zone_id: Hashable
    stream: str | int
    frame_region: tuple[float, float, float, float]
    tables: tuple[TableRegion, ...] = ()
    table_detection_regions: tuple[TableRegion, ...] = ()
    tracker: ZoneTracker = field(init=False)
    identities: dict[int, _IdentityCache] = field(default_factory=dict)

    latest_frame: Optional[np.ndarray] = None
    latest_timestamp: Optional[float] = None
    latest_sequence: int = 0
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


def _table_id(value: object, generated: str) -> TableId:
    if value is None:
        return generated
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("table_id must be a string or integer")
    if isinstance(value, str) and not value.strip():
        return generated
    return value


def _tables_for_zone(zone: Mapping[str, object], zone_id: Hashable) -> tuple[TableRegion, ...]:
    raw_tables = zone.get("tables") or []
    if not isinstance(raw_tables, Sequence) or isinstance(raw_tables, (str, bytes)):
        raise ValueError("tables must be a list")
    tables: list[TableRegion] = []
    generated_prefix = str(zone_id)

    for index, raw_table in enumerate(raw_tables, start=1):
        generated = f"{generated_prefix}-table-{index}"
        if isinstance(raw_table, Mapping):
            table_id = _table_id(
                raw_table.get("table_id", raw_table.get("id")), generated
            )
            if raw_table.get("region") is not None:
                region = raw_table["region"]
            elif raw_table.get("box") is not None:
                region = raw_table["box"]
            elif raw_table.get("bbox_xywh") is not None:
                region = raw_table["bbox_xywh"]
            elif raw_table.get("coordinates") is not None:
                coordinates = raw_table["coordinates"]
                dimensions = raw_table.get("dimensions")
                if (
                    isinstance(coordinates, Sequence)
                    and isinstance(dimensions, Sequence)
                    and len(coordinates) == 2
                    and len(dimensions) == 2
                ):
                    region = list(coordinates) + list(dimensions)
                else:
                    region = None
            else:
                region = None
            name = f"table {table_id!r}"
        else:
            table_id = generated
            region = raw_table
            name = f"table {table_id!r}"
        if region is None:
            raise ValueError(
                f"table {table_id!r} requires region [x, y, width, height]"
            )
        x, y, width, height = _region_xywh(region, name)
        tables.append(
            TableRegion(
                table_id=table_id,
                coordinates=(x, y),
                dimensions=(width, height),
            )
        )
    return tuple(tables)


def _table_detection_regions_for_zone(
    zone: Mapping[str, object], tables: tuple[TableRegion, ...], zone_id: Hashable
) -> tuple[TableRegion, ...]:
    """Resolve optional expanded YOLO detection crops for configured tables.

    The detection region may include chairs, seated bodies, and approach
    context. When omitted, the configured table region itself is used so
    existing configurations remain valid. Occupancy geometry remains the
    separate ``TableRegion`` values emitted to the occupancy callback.
    """

    raw_tables = zone.get("tables") or []
    if not isinstance(raw_tables, Sequence) or isinstance(raw_tables, (str, bytes)):
        raise ValueError("tables must be a list")
    if len(raw_tables) != len(tables):
        raise ValueError("table detection regions do not match configured tables")

    regions: list[TableRegion] = []
    for raw_table, table in zip(raw_tables, tables):
        if isinstance(raw_table, Mapping) and raw_table.get("detection_region") is not None:
            region = raw_table["detection_region"]
        else:
            region = list(table.coordinates) + list(table.dimensions)
        x, y, width, height = _region_xywh(region, f"table {table.table_id!r} detection_region")
        regions.append(
            TableRegion(
                table_id=table.table_id,
                coordinates=(x, y),
                dimensions=(width, height),
            )
        )
    return tuple(regions)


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


def _readonly_frame(frame: np.ndarray) -> np.ndarray:
    readonly = frame.copy()
    readonly.flags.writeable = False
    return readonly


def _full_frame_detections(
    raw_detections: Sequence[Detection],
    *,
    offset_x: float,
    offset_y: float,
    frame_width: int,
    frame_height: int,
    source: str,
    table_id: Optional[TableId] = None,
) -> list[Detection]:
    """Translate validated crop-local detections into full-frame observations."""

    detections: list[Detection] = []
    for raw_detection in raw_detections or []:
        confidence = float(raw_detection.confidence)
        if not math.isfinite(confidence):
            continue
        local_box = tuple(float(value) for value in raw_detection.bbox)
        if len(local_box) != 4 or not all(math.isfinite(value) for value in local_box):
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
        detections.append(
            Detection(
                bbox=full_box,
                confidence=confidence,
                source=source,
                table_id=table_id,
                corroborated=bool(getattr(raw_detection, "corroborated", False)),
            )
        )
    return detections


class VisionEngine:
    """Produce one :class:`Scene` per observed frame per independent zone."""

    def __init__(
        self,
        config_path: str | os.PathLike[str] = "vision/config.json",
        buffer_limit: int = 500,
        *,
        detector: Optional[PersonDetector] = None,
        detect_table_people: TablePeopleDetector = default_table_people,
        identify_staff: StaffIdentifier = default_identify_staff,
        detect_table_occupancy: TableOccupancyDetector = default_table_occupancy,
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
        self._detect_table_people = detect_table_people
        self._identify_staff = identify_staff
        self._detect_table_occupancy = detect_table_occupancy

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
        self._table_crop_min_confidence = _finite_number(
            self._config.get("table_crop_min_confidence", 0.5),
            "table_crop_min_confidence",
        )
        if not 0.0 <= self._table_crop_min_confidence <= 1.0:
            raise ValueError("table_crop_min_confidence must be between zero and one")

        self._matching_threshold = _finite_number(
            self._config.get("matching_threshold", 0.65), "matching_threshold"
        )
        self._lost_seconds = _finite_number(
            self._config.get("lost_seconds", 1.5), "lost_seconds"
        )
        self._min_hits = int(self._config.get("min_hits", 2))
        self._reid_interval_seconds = _finite_number(
            self._config.get("reid_interval_seconds", 1.0),
            "reid_interval_seconds",
        )
        if self._reid_interval_seconds < 0.0:
            raise ValueError("reid_interval_seconds must be non-negative")

        self._fusion_iou_threshold = _finite_number(
            self._config.get("fusion_iou_threshold", 0.20), "fusion_iou_threshold"
        )
        self._fusion_containment_threshold = _finite_number(
            self._config.get("fusion_containment_threshold", 0.65),
            "fusion_containment_threshold",
        )
        self._fusion_center_threshold = _finite_number(
            self._config.get("fusion_center_threshold", 0.75), "fusion_center_threshold"
        )
        if not all(
            0.0 <= value <= 1.0
            for value in (
                self._fusion_iou_threshold,
                self._fusion_containment_threshold,
                self._fusion_center_threshold,
            )
        ):
            raise ValueError("fusion thresholds must be between zero and one")
        if self._fusion_iou_threshold == 0.0 and self._fusion_containment_threshold == 0.0:
            raise ValueError("at least one fusion overlap threshold must be positive")

        self._transition_matching_threshold = _finite_number(
            self._config.get("transition_matching_threshold", 0.75),
            "transition_matching_threshold",
        )
        self._transition_max_seconds = _finite_number(
            self._config.get("transition_max_seconds", self._lost_seconds),
            "transition_max_seconds",
        )
        if self._transition_matching_threshold <= 0.0:
            raise ValueError("transition_matching_threshold must be positive")
        if not 0.0 <= self._transition_max_seconds <= self._lost_seconds:
            raise ValueError("transition_max_seconds must be between zero and lost_seconds")
        self._transition_region_margin = _finite_number(
            self._config.get("transition_region_margin", 0.5),
            "transition_region_margin",
        )
        if self._transition_region_margin < 0.0:
            raise ValueError("transition_region_margin must be non-negative")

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
            tables = _tables_for_zone(raw_zone, zone_id)
            zones.append(
                _ZoneState(
                    zone_id=zone_id,
                    stream=_stream_url(raw_zone, self._config),
                    frame_region=frame_region,
                    tables=tables,
                    table_detection_regions=_table_detection_regions_for_zone(
                        raw_zone, tables, zone_id
                    ),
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
                transition_matching_threshold=self._transition_matching_threshold,
                transition_max_seconds=self._transition_max_seconds,
                transition_region_margin=self._transition_region_margin,
                transition_regions={
                    region.table_id: region.bbox_xyxy
                    for region in zone.table_detection_regions
                },
            )

    def _allocate_track_id(self) -> int:
        # The coordinated producer normally supplies IDs, but the lock keeps
        # independently tested trackers safe and IDs are never reused.
        with self._track_id_lock:
            return next(self._track_id_counter)

    def _reset_tracking(self) -> None:
        for zone in self._zones:
            zone.tracker.reset()
            zone.identities.clear()
            zone.next_due = time.monotonic()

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
                with zone.latest_lock:
                    zone.latest_sequence += 1
                    zone.latest_frame = owned_frame
                    zone.latest_timestamp = captured_at
        finally:
            if capture is not None:
                capture.release()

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
        return _PendingFrame(frame=frame, timestamp=captured_at, sequence=sequence)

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
        general_detections = _full_frame_detections(
            raw_detections,
            offset_x=offset_x,
            offset_y=offset_y,
            frame_width=frame_width,
            frame_height=frame_height,
            source=GENERAL_PERSON_SOURCE,
        )

        readonly_frame = _readonly_frame(full_frame)
        table_detections = self._collect_table_detections(
            zone,
            full_frame,
            readonly_frame,
            timestamp,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        detections = reconcile_detections(
            general_detections,
            table_detections,
            iou_threshold=self._fusion_iou_threshold,
            containment_threshold=self._fusion_containment_threshold,
            center_threshold=self._fusion_center_threshold,
            table_crop_min_confidence=self._table_crop_min_confidence,
        )

        matches: list[TrackMatch] = zone.tracker.update(detections, timestamp)
        people = self._build_tracked_people(zone, full_frame, matches, timestamp)
        identity_caches = zone.identities
        for person in people:
            cache = identity_caches.setdefault(person.track_id, _IdentityCache())
            cache.last_seen = timestamp
            person.previous_staff_id = cache.staff_id
            person.staff_id = cache.staff_id
            person.last_identified_at = cache.last_identified_at
            person.identification_due = self._identification_due(cache, timestamp)

        people_to_identify = [person for person in people if person.identification_due]
        if people_to_identify:
            request = StaffIdentificationRequest(
                zone_id=zone.zone_id,
                timestamp=timestamp,
                frame=readonly_frame,
                people=people_to_identify,
            )
            results = self._identify_staff(request) or {}
            for person in people_to_identify:
                cache = identity_caches[person.track_id]
                cache.checked = True
                cache.last_identified_at = timestamp
                if person.track_id in results:
                    resolved_staff_id = results[person.track_id]
                    if resolved_staff_id is None:
                        cache.staff_id = None
                    elif isinstance(resolved_staff_id, str) and resolved_staff_id.strip():
                        cache.staff_id = resolved_staff_id.strip()
                    else:
                        raise ValueError(
                            f"identify_staff returned invalid staff_id for track {person.track_id}"
                        )
                person.staff_id = cache.staff_id
                person.identification_due = False

        for person in people:
            cache = identity_caches[person.track_id]
            person.staff_id = cache.staff_id

        occupancy_request = TableOccupancyRequest(
            zone_id=zone.zone_id,
            timestamp=timestamp,
            frame=readonly_frame,
            tables=zone.tables,
            people=people,
        )
        occupancy_results = self._detect_table_occupancy(occupancy_request) or {}

        scene_objects: list[VPerson | VTable] = []
        for person in people:
            coordinates, dimensions = _vision_geometry(person.bbox, frame_width, frame_height)
            if person.staff_id is not None:
                scene_objects.append(
                    VStaff(
                        coordinates=coordinates,
                        dimensions=dimensions,
                        track_id=person.track_id,
                        staff_id=person.staff_id,
                    )
                )
            else:
                scene_objects.append(
                    VPerson(
                        coordinates=coordinates,
                        dimensions=dimensions,
                        track_id=person.track_id,
                    )
                )

        valid_track_ids = {person.track_id for person in people}
        claimed_occupant_ids: set[int] = set()
        for table in zone.tables:
            returned_occupants = occupancy_results.get(table.table_id, []) or []
            occupants = _valid_occupants(
                returned_occupants,
                valid_track_ids,
                claimed_occupant_ids=claimed_occupant_ids,
            )
            scene_objects.append(
                VTable(
                    coordinates=list(table.coordinates),
                    dimensions=list(table.dimensions),
                    table_id=table.table_id,
                    occupants=occupants,
                )
            )

        self._prune_identity_cache(zone, timestamp)
        return Scene(zone_id=zone.zone_id, timestamp=timestamp, detected_objects=scene_objects)

    def _collect_table_detections(
        self,
        zone: _ZoneState,
        full_frame: np.ndarray,
        readonly_frame: np.ndarray,
        timestamp: float,
        *,
        frame_width: int,
        frame_height: int,
    ) -> list[Detection]:
        """Invoke the external crop detector and normalize its local boxes.

        YOLO, batching, letterboxing, and model thresholds belong to the crop
        callback. This core method owns crop extraction and conversion of the
        returned crop-local boxes into full-frame tracker observations.
        """

        crops: list[TableCrop] = []
        for region in zone.table_detection_regions:
            image, left, top = _crop_region(full_frame, region.bbox_xywh)
            if image.size == 0:
                continue
            image.flags.writeable = False
            crops.append(
                TableCrop(
                    table_id=region.table_id,
                    coordinates=(float(left), float(top)),
                    dimensions=(float(image.shape[1]), float(image.shape[0])),
                    image=image,
                )
            )
        if not crops:
            return []

        results = self._detect_table_people(
            TablePeopleDetectionRequest(
                zone_id=zone.zone_id,
                timestamp=timestamp,
                frame=readonly_frame,
                crops=tuple(crops),
            )
        ) or {}
        valid_table_ids = {crop.table_id for crop in crops}
        unknown_table_ids = [table_id for table_id in results if table_id not in valid_table_ids]
        if unknown_table_ids:
            LOGGER.warning(
                "Ignoring table-crop detections for unknown table IDs %r in zone %r",
                unknown_table_ids,
                zone.zone_id,
            )

        detections: list[Detection] = []
        for crop in crops:
            detections.extend(
                _full_frame_detections(
                    results.get(crop.table_id, []) or [],
                    offset_x=crop.coordinates[0],
                    offset_y=crop.coordinates[1],
                    frame_width=frame_width,
                    frame_height=frame_height,
                    source=TABLE_CROP_PERSON_SOURCE,
                    table_id=crop.table_id,
                )
            )
        return detections

    def _identification_due(self, cache: _IdentityCache, timestamp: float) -> bool:
        if not cache.checked or cache.last_identified_at is None:
            return True
        if self._reid_interval_seconds == 0.0:
            return True
        return timestamp - cache.last_identified_at >= self._reid_interval_seconds

    def _build_tracked_people(
        self,
        zone: _ZoneState,
        frame: np.ndarray,
        matches: Sequence[TrackMatch],
        timestamp: float,
    ) -> list[TrackedPerson]:
        people: list[TrackedPerson] = []
        for match in matches:
            frame_height, frame_width = frame.shape[:2]
            bbox = _clip_box(match.bbox, frame_width, frame_height)
            people.append(
                TrackedPerson(
                    track_id=match.track_id,
                    bbox=bbox,
                    confidence=match.confidence,
                    crop=_crop_xyxy(frame, bbox),
                    first_seen=match.first_seen,
                    last_seen=match.last_seen,
                    hit_count=match.hit_count,
                    track_age=match.track_age,
                    track_length=match.hit_count,
                    previous_staff_id=None,
                    staff_id=None,
                )
            )
        return people

    def _prune_identity_cache(self, zone: _ZoneState, timestamp: float) -> None:
        active = {track_id for track_id in zone.tracker.known_track_ids}
        retention = self._lost_seconds + self.frame_interval
        for track_id, cache in list(zone.identities.items()):
            if track_id in active:
                continue
            if cache.last_seen is not None and timestamp - cache.last_seen > retention:
                del zone.identities[track_id]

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


def _valid_occupants(
    returned: object,
    valid_track_ids: set[int],
    *,
    claimed_occupant_ids: Optional[set[int]] = None,
) -> tuple[int, ...]:
    if isinstance(returned, (str, bytes)):
        raise ValueError("occupant collections must contain track IDs, not strings")
    if not isinstance(returned, Sequence):
        raise ValueError("occupant collections must be sequences of track IDs")
    occupants: list[int] = []
    seen: set[int] = set()
    for track_id in returned:
        if isinstance(track_id, bool) or not isinstance(track_id, int):
            raise ValueError(f"invalid occupant track ID {track_id!r}")
        if (
            track_id not in valid_track_ids
            or track_id in seen
            or (claimed_occupant_ids is not None and track_id in claimed_occupant_ids)
        ):
            # Unknown/stale IDs and a track already claimed by an earlier table
            # are ignored rather than emitted into an inconsistent current-
            # occupant snapshot. Duplicate IDs within one table are harmless.
            if track_id in seen:
                continue
            LOGGER.warning("Ignoring unknown or already-claimed occupant track ID %r", track_id)
            continue
        occupants.append(track_id)
        seen.add(track_id)
        if claimed_occupant_ids is not None:
            claimed_occupant_ids.add(track_id)
    return tuple(occupants)


def _vision_geometry(
    bbox: Sequence[float], frame_width: int, frame_height: int
) -> tuple[list[float], list[float]]:
    x1, y1, x2, y2 = _clip_box(bbox, frame_width, frame_height)
    return [x1, y1], [max(0.0, x2 - x1), max(0.0, y2 - y1)]
