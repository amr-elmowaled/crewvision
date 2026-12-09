"""External implementation handoffs used by the core vision engine.

The engine owns capture, coordinate conversion, duplicate reconciliation,
short-term tracking, and scene construction. The three callbacks below are
intentionally neutral scaffolds for their owning developers.
"""

from __future__ import annotations

if __package__:
    from .contracts import (
        StaffIdentificationRequest,
        StaffIdentificationResult,
        TableOccupancyRequest,
        TableOccupancyResult,
        TablePeopleDetectionRequest,
        TablePeopleDetectionResult,
    )
else:
    from contracts import (
        StaffIdentificationRequest,
        StaffIdentificationResult,
        TableOccupancyRequest,
        TableOccupancyResult,
        TablePeopleDetectionRequest,
        TablePeopleDetectionResult,
    )


def detect_table_people(request: TablePeopleDetectionRequest) -> TablePeopleDetectionResult:
    """Return crop-local person boxes for every table crop.

    **IMPLEMENTATION HANDOFF — TABLE-CROP/YOLO DEVELOPER.** Implement the
    batched YOLO26n inference here, or inject another callable with this exact
    contract into ``VisionEngine(detect_table_people=...)``. This callback owns
    crop preprocessing, resize/letterbox inversion to crop-local pixels, model
    inference, per-model confidence filtering, and detector-internal NMS.

    ``request.crops`` contains all configured table detection crops from one
    captured frame. Each ``TableCrop`` has a ``table_id``, an independently
    clipped read-only BGR ``image``, its full-frame crop geometry, and explicit
    color/bbox formats. Batch these images rather than starting one model or
    uncontrolled inference worker per table/camera. ``request.frame`` is the
    same full frame and is supplied read-only for additional context if needed.

    Return ``table_id -> Sequence[Detection]``. Every ``Detection.bbox`` must be
    an ``(x1, y1, x2, y2)`` box in pixels **local to that TableCrop.image**, not
    full-frame coordinates and not resized/letterboxed model coordinates. Omit
    empty crops. Do not return track IDs, permanent identities, table occupancy,
    or cumulative/current counts. The engine sets source/table metadata,
    translates boxes to full-frame coordinates, reconciles duplicates, and runs
    the single shared tracker.

    The neutral scaffold returns no crop detections.
    """

    del request
    return {}


def identify_staff(request: StaffIdentificationRequest) -> StaffIdentificationResult:
    """Return permanent individual staff IDs for due tracks using OSNet.

    **IMPLEMENTATION HANDOFF — OSNET/STAFF-IDENTITY DEVELOPER.** The caller
    supplies batched full frames, independently clipped BGR person crops,
    full-frame xyxy boxes, track IDs, confidence, timestamps, track age/length,
    and previously resolved staff IDs. Crop-table person detection and employee
    identification remain separate handoffs.

    Return ``track_id -> permanent_staff_id`` for confidently identified
    employees. Return ``track_id -> None`` to confidently clear non-employee
    status. **Omit a track to retain its currently cached ID when OSNet has no
    confident update.** A string ``staff_id`` must identify one employee across
    tracks and zones, not a local track or a venue. Invalid IDs drop the frame
    rather than emitting fabricated identity.

    The intended implementation owns OSNet embeddings, the enrolled per-venue
    employee gallery, matching thresholds, and temporal hysteresis. No OSNet
    inference is performed by the short-term tracker. Unknown/customer people
    do not require permanent identity. This neutral scaffold returns no updates.
    """

    del request
    return {}


def detect_table_occupancy(request: TableOccupancyRequest) -> TableOccupancyResult:
    """Return currently occupied configured tables using reconciled tracks.

    **IMPLEMENTATION HANDOFF — TABLE-OCCUPANCY DEVELOPER.** The caller supplies
    all configured table IDs and full-frame ``[x, y, width, height]`` regions,
    the read-only full-frame BGR frame, capture timestamp, zone ID, and all
    currently observed people after cross-detector reconciliation and tracking.
    Each person includes one track ID, full-frame xyxy box, confidence, clipped
    BGR crop, track history, and resolved ``staff_id``.

    Return ``table_id -> current_occupant_track_ids``. Valid occupant IDs are
    currently visible track IDs in this scene. Unknown/stale IDs and duplicates
    are ignored by the engine; a track returned for multiple tables is emitted
    only for the first configured table. Empty/omitted tables are emitted empty.
    Employee exclusion, seat geometry, and temporal smoothing belong here. Do
    not run another person detector or count raw RF-DETR/YOLO observations.

    A callback exception drops the frame rather than reporting false vacancy.
    The neutral scaffold returns no occupied tables.
    """

    del request
    return {}


__all__ = ["detect_table_people", "identify_staff", "detect_table_occupancy"]
