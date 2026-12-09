"""Lightweight per-zone, CPU-only ByteTrack-style multi-person tracking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Callable, Hashable, Iterable, Mapping, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .contracts import BBoxXYXY, Detection
else:
    from contracts import BBoxXYXY, Detection


EPS = 1e-6
INF = 1e6


def _center(box: BBoxXYXY) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _size(box: BBoxXYXY) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (max(EPS, x2 - x1), max(EPS, y2 - y1))


def _iou(a: BBoxXYXY, b: BBoxXYXY) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if intersection <= 0.0:
        return 0.0
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = a_area + b_area - intersection
    return intersection / union if union > EPS else 0.0


def _xyxy_to_cxcywh(box: BBoxXYXY) -> np.ndarray:
    x1, y1, x2, y2 = box
    width = max(EPS, x2 - x1)
    height = max(EPS, y2 - y1)
    return np.array(
        [(x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height], dtype=float
    )


def _cxcywh_to_xyxy(values: Iterable[float]) -> BBoxXYXY:
    cx, cy, width, height = values
    width = max(EPS, float(width))
    height = max(EPS, float(height))
    return (
        float(cx - width / 2.0),
        float(cy - height / 2.0),
        float(cx + width / 2.0),
        float(cy + height / 2.0),
    )


@dataclass
class _KalmanFilter:
    """Constant-velocity Kalman filter over cx, cy, width, height."""

    observation: BBoxXYXY
    x: np.ndarray = field(init=False)
    p: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        observation = _xyxy_to_cxcywh(self.observation)
        self.x = np.zeros(8, dtype=float)
        self.x[:4] = observation
        self.p = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 10.0, 10.0])

    @property
    def predicted_bbox(self) -> BBoxXYXY:
        return _cxcywh_to_xyxy(self.x[:4])

    def predict(self, dt: float) -> None:
        dt = max(0.0, min(float(dt), 2.0))
        if dt == 0.0:
            return
        f = np.eye(8)
        f[0, 4] = dt
        f[1, 5] = dt
        f[2, 6] = dt
        f[3, 7] = dt
        # Process noise is intentionally modest: CCTV targets move smoothly and
        # inference runs at 5 FPS rather than a typical 30 FPS camera rate.
        q_diag = np.array([1.0, 1.0, 0.25, 0.25, 2.0, 2.0, 0.5, 0.5])
        q = np.diag(q_diag * max(dt, 0.05))
        self.x = f @ self.x
        self.x[2] = max(EPS, self.x[2])
        self.x[3] = max(EPS, self.x[3])
        self.p = f @ self.p @ f.T + q
        self.p = (self.p + self.p.T) / 2.0

    def update(self, observation: BBoxXYXY) -> None:
        z = _xyxy_to_cxcywh(observation)
        h = np.zeros((4, 8), dtype=float)
        h[0, 0] = h[1, 1] = h[2, 2] = h[3, 3] = 1.0
        r = np.diag([1.5, 1.5, 4.0, 4.0])
        innovation = z - h @ self.x
        projected = h @ self.p @ h.T + r
        try:
            kalman_gain = self.p @ h.T @ np.linalg.inv(projected)
        except np.linalg.LinAlgError:
            kalman_gain = self.p @ h.T @ np.linalg.pinv(projected)
        self.x = self.x + kalman_gain @ innovation
        self.x[2] = max(EPS, self.x[2])
        self.x[3] = max(EPS, self.x[3])
        self.p = (np.eye(8) - kalman_gain @ h) @ self.p
        self.p = (self.p + self.p.T) / 2.0


@dataclass
class _Track:
    track_id: int
    kf: _KalmanFilter
    first_seen: float
    last_seen: float
    confidence: float
    state: str = "tentative"
    hit_count: int = 1
    missed: int = 0
    last_observed: BBoxXYXY = (0.0, 0.0, 0.0, 0.0)
    last_source: str = "unknown"
    last_table_id: Optional[Hashable] = None

    def __post_init__(self) -> None:
        if self.last_observed == (0.0, 0.0, 0.0, 0.0):
            self.last_observed = self.kf.observation


@dataclass(frozen=True)
class TrackMatch:
    """A confirmed track matched to a detection in the current frame."""

    track_id: int
    bbox: BBoxXYXY
    confidence: float
    first_seen: float
    last_seen: float
    hit_count: int
    track_age: float
    source: str = "unknown"
    table_id: Optional[Hashable] = None


def _motion_cost(track: _Track, detection_box: BBoxXYXY, matching_threshold: float) -> float:
    predicted = track.kf.predicted_bbox
    overlap = _iou(detection_box, predicted)
    iou_cost = 1.0 - overlap

    det_cx, det_cy = _center(detection_box)
    pred_cx, pred_cy = _center(predicted)
    distance = math.hypot(det_cx - pred_cx, det_cy - pred_cy)
    pred_w, pred_h = _size(predicted)
    det_w, det_h = _size(detection_box)
    diagonal = max(1.0, math.hypot(pred_w, pred_h))
    center_norm = distance / diagonal
    cost = 0.7 * iou_cost + 0.3 * min(center_norm, 1.0)

    nearby_center = distance <= max(5.0, 1.5 * max(pred_w, pred_h, det_w, det_h))
    sufficient_overlap = overlap > 0.01
    if not (nearby_center or sufficient_overlap):
        return INF
    return cost if cost <= matching_threshold else INF


def _associate(
    tracks: list[_Track],
    track_indices: list[int],
    detections: list[Detection],
    detection_indices: list[int],
    matching_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment returning original track/detection indices."""

    if not track_indices or not detection_indices:
        return [], list(track_indices), list(detection_indices)

    costs = np.full((len(track_indices), len(detection_indices)), INF, dtype=float)
    for row, track_index in enumerate(track_indices):
        for column, detection_index in enumerate(detection_indices):
            costs[row, column] = _motion_cost(
                tracks[track_index], detections[detection_index].bbox, matching_threshold
            )

    rows, columns = linear_sum_assignment(costs)
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()
    for row, column in zip(rows, columns):
        if costs[row, column] >= INF / 2.0 or not math.isfinite(costs[row, column]):
            continue
        track_index = track_indices[int(row)]
        detection_index = detection_indices[int(column)]
        matches.append((track_index, detection_index))
        matched_tracks.add(track_index)
        matched_detections.add(detection_index)

    unmatched_tracks = [index for index in track_indices if index not in matched_tracks]
    unmatched_detections = [
        index for index in detection_indices if index not in matched_detections
    ]
    return matches, unmatched_tracks, unmatched_detections


def _intersection_area(a: BBoxXYXY, b: BBoxXYXY) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def _near_region(box: BBoxXYXY, region: BBoxXYXY, margin: float) -> bool:
    x1, y1, x2, y2 = region
    margin_x = max(0.0, x2 - x1) * margin
    margin_y = max(0.0, y2 - y1) * margin
    expanded = (x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y)
    return _intersection_area(box, expanded) > EPS


def _transition_cost(
    track: _Track,
    detection: Detection,
    timestamp: float,
    *,
    matching_threshold: float,
    max_seconds: float,
    regions: Mapping[Hashable, BBoxXYXY],
    region_margin: float,
) -> float:
    """Restricted standing/seated source-handoff cost.

    This pass is deliberately unavailable to ordinary same-source detections.
    A crop/general source change and a shared nearby table region are required,
    which avoids globally relaxing association in crowded dining areas.
    """

    if detection.source == track.last_source:
        return INF
    region_id = detection.table_id if detection.table_id is not None else track.last_table_id
    if region_id is None:
        return INF
    if (
        detection.table_id is not None
        and track.last_table_id is not None
        and detection.table_id != track.last_table_id
    ):
        return INF
    region = regions.get(region_id)
    if region is None or timestamp - track.last_seen > max_seconds:
        return INF
    if not _near_region(track.last_observed, region, region_margin):
        return INF
    if not _near_region(detection.bbox, region, region_margin):
        return INF

    predicted = track.kf.predicted_bbox
    overlap = _iou(detection.bbox, predicted)
    intersection = _intersection_area(detection.bbox, predicted)
    det_w, det_h = _size(detection.bbox)
    pred_w, pred_h = _size(predicted)
    smaller_area = max(EPS, min(det_w * det_h, pred_w * pred_h))
    containment = intersection / smaller_area

    det_cx, det_cy = _center(detection.bbox)
    pred_cx, pred_cy = _center(predicted)
    horizontal_distance = abs(det_cx - pred_cx)
    horizontal_limit = max(10.0, 1.5 * max(det_w, pred_w))
    if horizontal_distance > horizontal_limit:
        return INF

    distance = math.hypot(det_cx - pred_cx, det_cy - pred_cy)
    diagonal = max(1.0, math.hypot(pred_w, pred_h), math.hypot(det_w, det_h))
    center_norm = distance / diagonal
    center_limit = 1.25
    if center_norm > center_limit:
        return INF

    cost = (
        0.25 * (1.0 - overlap)
        + 0.25 * (1.0 - min(1.0, containment))
        + 0.30 * min(1.0, center_norm / center_limit)
        + 0.20 * min(1.0, horizontal_distance / horizontal_limit)
    )
    return cost if cost <= matching_threshold else INF


def _associate_transitions(
    tracks: list[_Track],
    track_indices: list[int],
    detections: list[Detection],
    detection_indices: list[int],
    timestamp: float,
    *,
    matching_threshold: float,
    max_seconds: float,
    regions: Mapping[Hashable, BBoxXYXY],
    region_margin: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """One-to-one recovery for unmatched crop/general source transitions."""

    if not track_indices or not detection_indices:
        return [], list(track_indices), list(detection_indices)
    costs = np.full((len(track_indices), len(detection_indices)), INF, dtype=float)
    for row, track_index in enumerate(track_indices):
        for column, detection_index in enumerate(detection_indices):
            costs[row, column] = _transition_cost(
                tracks[track_index],
                detections[detection_index],
                timestamp,
                matching_threshold=matching_threshold,
                max_seconds=max_seconds,
                regions=regions,
                region_margin=region_margin,
            )

    rows, columns = linear_sum_assignment(costs)
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()
    for row, column in zip(rows, columns):
        if costs[row, column] >= INF / 2.0 or not math.isfinite(costs[row, column]):
            continue
        track_index = track_indices[int(row)]
        detection_index = detection_indices[int(column)]
        matches.append((track_index, detection_index))
        matched_tracks.add(track_index)
        matched_detections.add(detection_index)
    unmatched_tracks = [index for index in track_indices if index not in matched_tracks]
    unmatched_detections = [
        index for index in detection_indices if index not in matched_detections
    ]
    return matches, unmatched_tracks, unmatched_detections


class ZoneTracker:
    """Independent ByteTrack-style tracker for one camera zone.

    High-confidence detections are associated first. Remaining active tracks
    get a second association attempt against low-confidence detections. Only
    confirmed tracks with an observation in the current frame are returned.
    Staff identity is deliberately outside this short-term tracker.
    """

    def __init__(
        self,
        *,
        zone_id: object = "zone",
        id_factory: Optional[Callable[[], int]] = None,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        matching_threshold: float = 0.65,
        lost_seconds: float = 1.5,
        min_hits: int = 2,
        transition_matching_threshold: float = 0.75,
        transition_max_seconds: Optional[float] = None,
        transition_region_margin: float = 0.5,
        transition_regions: Optional[Mapping[Hashable, BBoxXYXY]] = None,
    ) -> None:
        if not 0.0 <= low_threshold <= high_threshold <= 1.0:
            raise ValueError("require 0 <= low_threshold <= high_threshold <= 1")
        if lost_seconds <= 0.0:
            raise ValueError("lost_seconds must be positive")
        if matching_threshold <= 0.0:
            raise ValueError("matching_threshold must be positive")
        if min_hits < 1:
            raise ValueError("min_hits must be at least one")
        if not math.isfinite(transition_matching_threshold) or transition_matching_threshold <= 0.0:
            raise ValueError("transition_matching_threshold must be positive and finite")
        effective_transition_max_seconds = (
            float(lost_seconds)
            if transition_max_seconds is None
            else float(transition_max_seconds)
        )
        if (
            not math.isfinite(effective_transition_max_seconds)
            or effective_transition_max_seconds < 0.0
            or effective_transition_max_seconds > lost_seconds
        ):
            raise ValueError("transition_max_seconds must be between zero and lost_seconds")
        if not math.isfinite(transition_region_margin) or transition_region_margin < 0.0:
            raise ValueError("transition_region_margin must be non-negative and finite")
        self.zone_id = zone_id
        self._id_factory = id_factory or _local_id_factory()
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.matching_threshold = float(matching_threshold)
        self.lost_seconds = float(lost_seconds)
        self.min_hits = int(min_hits)
        self.transition_matching_threshold = float(transition_matching_threshold)
        self.transition_max_seconds = effective_transition_max_seconds
        self.transition_region_margin = float(transition_region_margin)
        self.transition_regions = dict(transition_regions or {})
        self._tracks: list[_Track] = []
        self._last_timestamp: Optional[float] = None

    def reset(self) -> None:
        self._tracks.clear()
        self._last_timestamp = None

    @property
    def known_track_ids(self) -> tuple[int, ...]:
        return tuple(track.track_id for track in self._tracks)

    @staticmethod
    def _update(track: _Track, detection: Detection, timestamp: float, min_hits: int) -> None:
        observation = tuple(float(value) for value in detection.bbox)
        track.kf.update(observation)
        track.last_observed = observation
        track.last_seen = timestamp
        track.confidence = float(detection.confidence)
        track.last_source = detection.source
        track.last_table_id = detection.table_id
        track.hit_count += 1
        track.missed = 0
        track.state = "confirmed" if track.hit_count >= min_hits else "tentative"

    def _prune(self, timestamp: float, remove_tentative: set[int]) -> None:
        retained: list[_Track] = []
        for track in self._tracks:
            if track.track_id in remove_tentative:
                continue
            if track.state == "lost":
                if timestamp - track.last_seen <= self.lost_seconds:
                    retained.append(track)
                continue
            retained.append(track)
        self._tracks = retained

    def update(self, detections: Sequence[Detection], timestamp: float) -> list[TrackMatch]:
        """Process one frame in capture-time order and return confirmed people."""

        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._last_timestamp is not None:
            elapsed_since_last_frame = timestamp - self._last_timestamp
            if elapsed_since_last_frame < 0.0:
                raise ValueError("timestamps must be monotonic per zone")
            if elapsed_since_last_frame > self.lost_seconds:
                # Prevent Kalman extrapolation across a long stream/pause gap.
                # Track IDs are not reused; permanent staff IDs can reconnect.
                self._tracks.clear()
                dt = 0.0
            else:
                dt = elapsed_since_last_frame
        else:
            dt = 0.0

        for track in self._tracks:
            track.kf.predict(dt)

        valid_detections: list[Detection] = []
        for detection in detections:
            box = tuple(float(value) for value in detection.bbox)
            confidence = float(detection.confidence)
            if not all(math.isfinite(value) for value in box + (confidence,)):
                continue
            if confidence < self.low_threshold:
                continue
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            valid_detections.append(
                Detection(
                    box,
                    max(0.0, min(1.0, confidence)),
                    source=detection.source,
                    table_id=detection.table_id,
                    corroborated=detection.corroborated,
                )
            )

        high_indices = [
            index
            for index, detection in enumerate(valid_detections)
            if detection.confidence >= self.high_threshold
        ]
        low_indices = [
            index
            for index, detection in enumerate(valid_detections)
            if detection.confidence < self.high_threshold
        ]

        high_matches, _, unmatched_high = _associate(
            self._tracks,
            list(range(len(self._tracks))),
            valid_detections,
            high_indices,
            self.matching_threshold,
        )
        # _associate returns unmatched high detections as its third value.
        unmatched_high_detections = unmatched_high
        matched_tracks = {track_index for track_index, _ in high_matches}
        matched_detections = {detection_index for _, detection_index in high_matches}

        remaining_tracks = [
            index for index in range(len(self._tracks)) if index not in matched_tracks
        ]
        low_eligible_tracks = [
            index
            for index in remaining_tracks
            if self._tracks[index].state != "tentative"
        ]
        low_matches, _, _ = _associate(
            self._tracks,
            low_eligible_tracks,
            valid_detections,
            low_indices,
            self.matching_threshold + 0.1,
        )
        matched_tracks.update(track_index for track_index, _ in low_matches)
        matched_detections.update(detection_index for _, detection_index in low_matches)

        # A standing/full-body RF-DETR box and a seated/partial crop box can
        # fail ordinary IoU association. Give only unmatched source-switching
        # observations one restricted recovery attempt before spawning IDs.
        transition_tracks = [
            index for index in range(len(self._tracks)) if index not in matched_tracks
        ]
        transition_detections = [
            index for index in range(len(valid_detections)) if index not in matched_detections
        ]
        transition_matches, _, _ = _associate_transitions(
            self._tracks,
            transition_tracks,
            valid_detections,
            transition_detections,
            timestamp,
            matching_threshold=self.transition_matching_threshold,
            max_seconds=self.transition_max_seconds,
            regions=self.transition_regions,
            region_margin=self.transition_region_margin,
        )
        matched_tracks.update(track_index for track_index, _ in transition_matches)
        matched_detections.update(detection_index for _, detection_index in transition_matches)

        for track_index, detection_index in high_matches + low_matches + transition_matches:
            self._update(
                self._tracks[track_index],
                valid_detections[detection_index],
                timestamp,
                self.min_hits,
            )

        remove_tentative: set[int] = set()
        for index, track in enumerate(self._tracks):
            if index in matched_tracks:
                continue
            track.missed += 1
            if track.state == "tentative":
                remove_tentative.add(track.track_id)
            elif track.state == "confirmed":
                track.state = "lost"

        # New tracks are created only from high-confidence detections that were
        # not consumed by normal, low-confidence, or source-transition recovery.
        for detection_index in unmatched_high_detections:
            if detection_index in matched_detections:
                continue
            # A high detection returned as unmatched by round one can have been
            # consumed in round two; matched_detections is authoritative.
            detection = valid_detections[detection_index]
            track_id = int(self._id_factory())
            track = _Track(
                track_id=track_id,
                kf=_KalmanFilter(detection.bbox),
                first_seen=timestamp,
                last_seen=timestamp,
                confidence=detection.confidence,
                last_observed=detection.bbox,
                last_source=detection.source,
                last_table_id=detection.table_id,
            )
            track.state = "confirmed" if self.min_hits == 1 else "tentative"
            track.hit_count = 1
            if track.state == "confirmed":
                track.last_seen = timestamp
            self._tracks.append(track)

        self._prune(timestamp, remove_tentative)
        self._last_timestamp = timestamp

        results: list[TrackMatch] = []
        for track in self._tracks:
            if track.state != "confirmed":
                continue
            if track.last_seen != timestamp:
                continue
            results.append(
                TrackMatch(
                    track_id=track.track_id,
                    bbox=track.last_observed,
                    confidence=track.confidence,
                    first_seen=track.first_seen,
                    last_seen=track.last_seen,
                    hit_count=track.hit_count,
                    track_age=max(0.0, timestamp - track.first_seen),
                    source=track.last_source,
                    table_id=track.last_table_id,
                )
            )
        return results


def _local_id_factory() -> Callable[[], int]:
    next_id = 0

    def allocate() -> int:
        nonlocal next_id
        next_id += 1
        return next_id

    return allocate
