"""Data contracts passed between the vision pipeline and its handoff callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Mapping, Optional, Sequence

import numpy as np


BBoxXYXY = tuple[float, float, float, float]
TrackId = int
TableId = Hashable
StaffId = str

GENERAL_PERSON_SOURCE = "rfdetr"
TABLE_CROP_PERSON_SOURCE = "table_yolo"

# Bounding boxes use pixels in full-frame coordinates. BBoxXYXY means
# (x_top_left, y_top_left, x_bottom_right, y_bottom_right).
# Table regions use pixels in full-frame coordinates with [x, y, width, height].


@dataclass(frozen=True)
class Detection:
    """A person observation exchanged by detectors and the tracker.

    Detector adapters return ``bbox`` in xyxy pixels relative to their supplied
    crop. The engine translates every observation to full-frame coordinates
    before fusion and tracking. ``source`` and ``table_id`` are association
    metadata; neither one asserts that a person is seated or occupies a table.
    ``corroborated`` is true when duplicate reconciliation combined observations
    from multiple detector/crop outputs into this single observation.
    """

    bbox: BBoxXYXY
    confidence: float
    source: str = "unknown"
    table_id: Optional[TableId] = None
    corroborated: bool = False


@dataclass(frozen=True)
class TableRegion:
    """A statically configured table region."""

    table_id: TableId
    coordinates: tuple[float, float]
    dimensions: tuple[float, float]

    @property
    def bbox_xyxy(self) -> BBoxXYXY:
        x, y = self.coordinates
        width, height = self.dimensions
        return (x, y, x + width, y + height)

    @property
    def bbox_xywh(self) -> tuple[float, float, float, float]:
        x, y = self.coordinates
        width, height = self.dimensions
        return (x, y, width, height)


@dataclass(frozen=True)
class TableCrop:
    """One independently usable table-crop image for batched person inference.

    ``coordinates`` and ``dimensions`` describe the actual clipped image in
    full-frame pixels. Returned detections for this crop must use local xyxy
    pixels with ``(0, 0)`` at the top-left of ``image``. The engine translates
    them to full-frame coordinates; the callback must not do so itself.
    """

    table_id: TableId
    coordinates: tuple[float, float]
    dimensions: tuple[float, float]
    image: np.ndarray
    crop_color: str = "BGR"
    bbox_format: str = "xyxy"

    @property
    def bbox_xyxy(self) -> BBoxXYXY:
        x, y = self.coordinates
        width, height = self.dimensions
        return (x, y, x + width, y + height)

    @property
    def bbox_xywh(self) -> tuple[float, float, float, float]:
        x, y = self.coordinates
        width, height = self.dimensions
        return (x, y, width, height)


@dataclass
class TrackedPerson:
    """One currently observed person supplied to staff ID and occupancy code."""

    track_id: TrackId
    bbox: BBoxXYXY
    confidence: float
    crop: Optional[np.ndarray] = None
    crop_color: str = "BGR"
    bbox_format: str = "xyxy"

    first_seen: float = 0.0
    last_seen: float = 0.0
    hit_count: int = 0
    track_age: float = 0.0
    track_length: int = 0

    previous_staff_id: Optional[StaffId] = None
    staff_id: Optional[StaffId] = None
    identification_due: bool = False
    last_identified_at: Optional[float] = None

    @property
    def coordinates(self) -> tuple[float, float]:
        """Top-left pixel coordinates for VisionObject-compatible consumers."""

        x1, y1, _, _ = self.bbox
        return (x1, y1)

    @property
    def dimensions(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1, y2 - y1)


@dataclass(frozen=True)
class TablePeopleDetectionRequest:
    """Batched table crops supplied to the external crop-person detector.

    This is a **pre-tracking** handoff. The crop detector returns candidate
    person observations only; it must not assign track IDs, count occupants, or
    run staff identification. All crops come from the same captured frame as
    the general detector input. Images are read-only BGR arrays and may be
    batched, resized, or letterboxed internally by the callback implementation.
    """

    zone_id: Hashable
    timestamp: float
    frame: np.ndarray
    crops: Sequence[TableCrop]
    frame_color: str = "BGR"

    @property
    def capture_timestamp(self) -> float:
        return self.timestamp


@dataclass(frozen=True)
class StaffIdentificationRequest:
    """Batched request for permanent individual staff re-identification.

    ``frame`` is the full BGR image (OpenCV ordering), supplied read-only.
    Every person in ``people`` has an independently clipped BGR ``crop``.
    ``people`` contains only tracks due for a new or refreshed identification.
    ``previous_staff_id`` preserves the currently cached permanent ID, if any.
    ``zone_id`` is a disambiguator; staff IDs should be gallery-wide individual
    IDs shared across zones, not new IDs invented per camera.
    """

    zone_id: Hashable
    timestamp: float
    frame: np.ndarray
    people: Sequence[TrackedPerson]
    frame_color: str = "BGR"

    @property
    def capture_timestamp(self) -> float:
        return self.timestamp


@dataclass(frozen=True)
class TableOccupancyRequest:
    """Inputs for table occupancy classification/association.

    ``frame`` is the full read-only BGR frame. Table coordinates are fixed
    regions in full-frame pixels. People are currently confirmed detections;
    their boxes are xyxy and their staff IDs have already been resolved.
    ``tables`` contains *all* tables, including tables with no detected people,
    so occupancy state can be cleared. The callback may retain history keyed by
    zone/table/track to implement temporal smoothing.
    """

    zone_id: Hashable
    timestamp: float
    frame: np.ndarray
    tables: Sequence[TableRegion]
    people: Sequence[TrackedPerson]
    frame_color: str = "BGR"

    @property
    def capture_timestamp(self) -> float:
        return self.timestamp


# track_id -> permanent staff ID, None, or omitted:
#   str staff ID: confidently identified employee
#   None: confidently not employee / cannot be classified; clear cached staff
#   omitted: no update; retain currently cached staff ID
# table_id -> crop-local person detections. Missing table IDs mean no people.
TablePeopleDetectionResult = Mapping[TableId, Sequence[Detection]]
TablePeopleDetector = Callable[[TablePeopleDetectionRequest], TablePeopleDetectionResult]
StaffIdentificationResult = Mapping[TrackId, Optional[StaffId]]
StaffIdentifier = Callable[[StaffIdentificationRequest], StaffIdentificationResult]
TableOccupancyResult = Mapping[TableId, Sequence[TrackId]]
TableOccupancyDetector = Callable[[TableOccupancyRequest], TableOccupancyResult]
