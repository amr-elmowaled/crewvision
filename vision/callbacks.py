"""Separate integration points reserved for the staff-ID and occupancy teams."""

from __future__ import annotations

if __package__:
    from .contracts import (
        StaffIdentificationRequest,
        StaffIdentificationResult,
        TableOccupancyRequest,
        TableOccupancyResult,
    )
else:
    from contracts import (
        StaffIdentificationRequest,
        StaffIdentificationResult,
        TableOccupancyRequest,
        TableOccupancyResult,
    )


def identify_staff(request: StaffIdentificationRequest) -> StaffIdentificationResult:
    """Return permanent individual staff IDs for due tracks using OSNet.

    **Implementation handoff.** The caller supplies batched full frames,
    independently clipped BGR person crops, full-frame xyxy boxes, track IDs,
    confidence, timestamps, track age/length, and previously resolved staff IDs.

    Return a mapping ``track_id -> staff_id``. A string ``staff_id`` must be a
    stable permanent identifier for one employee, not merely a local track ID.
    Return ``None`` for tracks confidently known not to be employees. Omit a
    track when OSNet has no confident update; the engine will retain its cached
    identity. Matching against enrolled employees, OSNet feature extraction,
    embeddings galleries, and confidence/hysteresis policy belong in this
    function. No OSNet inference is performed by the short-term tracker.

    The neutral scaffold returns no updates. Known people therefore remain
    ``VPerson`` until this function is implemented.
    """

    del request
    return {}


def detect_table_occupancy(request: TableOccupancyRequest) -> TableOccupancyResult:
    """Return currently occupied configured tables.

    **Implementation handoff.** The caller supplies all configured table IDs
    and full-frame ``[x, y, width, height]`` regions, the read-only BGR frame,
    capture timestamp, zone ID, and all currently observed people. Each person
    includes track ID, full-frame xyxy box, confidence, clipped BGR crop,
    track history, and ``staff_id`` (or ``None`` for customers/unresolved
    people). Table detection is intentionally not run in the engine.

    Return ``table_id -> occupant_track_ids``. Valid occupant IDs are currently
    visible track IDs in this scene; unknown table IDs and duplicate IDs are
    ignored by the engine. Omitted/empty tables are reported empty. Employee
    exclusion, geometry, seat association, and temporal smoothing belong in
    this function. The caller emits a ``VTable`` for every table on every scene.

    The neutral scaffold returns no occupied tables.
    """

    del request
    return {}


__all__ = ["identify_staff", "detect_table_occupancy"]
