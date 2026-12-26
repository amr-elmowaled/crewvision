"""Data contracts passed between the vision pipeline and its staff-ID handoff."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Hashable, Literal, Mapping, Optional, Sequence, Union

import numpy as np


BBoxXYXY = tuple[float, float, float, float]
TrackId = int
TableId = Hashable
StaffId = str

# Bounding boxes use pixels in full-frame coordinates. BBoxXYXY means
# (x_top_left, y_top_left, x_bottom_right, y_bottom_right).
# Table regions use pixels in full-frame coordinates with [x, y, width, height].


@dataclass(frozen=True)
class Detection:
    """A person detection returned by a detector.

    ``bbox`` uses xyxy pixel coordinates relative to the supplied crop.  The
    pipeline translates it back to full-frame coordinates before tracking.
    """

    bbox: BBoxXYXY
    confidence: float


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


@dataclass
class TrackedPerson:
    """One currently observed person supplied to staff-ID processing."""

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
    identity_state: str = "unknown"
    identity_updated_at: Optional[float] = None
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
class StaffIdentificationRequest:
    """Batched request for permanent individual staff re-identification.

    ``people`` contains only confirmed tracks due for a new or refreshed
    identification. Every person has an independently clipped BGR ``crop`` and
    full-frame xyxy ``bbox``. ``previous_staff_id`` is the track's currently
    committed permanent ID, if any. ``zone_id`` is also the camera-zone context
    used for zone-aware gallery matching; staff IDs are gallery-wide individual
    IDs shared across zones, not IDs invented per camera.
    """

    zone_id: Hashable
    timestamp: float
    people: Sequence[TrackedPerson]

    @property
    def capture_timestamp(self) -> float:
        return self.timestamp


StaffObservationDecision = Literal["match", "no_match", "indeterminate"]


@dataclass(frozen=True)
class StaffObservation:
    """One staff-ReID observation for one due track.

    ``match`` means this single observation supports ``staff_id`` under the
    configured similarity/margin policy; the engine's temporal resolver still
    decides whether that candidate becomes the committed identity. ``no_match``
    means the crop was usable but did not produce an acceptable gallery match.
    ``indeterminate`` means there is insufficient evidence and the observation
    must not clear or replace a committed identity by itself.
    """

    track_id: TrackId
    decision: StaffObservationDecision
    staff_id: Optional[StaffId] = None
    similarity: Optional[float] = None
    runner_up_similarity: Optional[float] = None
    gallery_revision: Optional[str] = None


# Structured observations are the production contract. A mapping is accepted
# by VisionEngine as a compatibility convenience for simple test/legacy
# identifiers: string -> match, None -> no_match, omitted -> indeterminate.
StaffIdentificationResult = Union[
    Mapping[TrackId, Optional[StaffId]], Sequence[StaffObservation]
]
StaffIdentifier = Callable[[StaffIdentificationRequest], StaffIdentificationResult]
