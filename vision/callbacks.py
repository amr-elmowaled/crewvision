"""Neutral staff-identification handoff used when ReID is disabled."""

from __future__ import annotations

if __package__:
    from .contracts import (
        StaffIdentificationRequest,
        StaffIdentificationResult,
    )
else:
    from contracts import (
        StaffIdentificationRequest,
        StaffIdentificationResult,
    )


def identify_staff(request: StaffIdentificationRequest) -> StaffIdentificationResult:
    """Return no identity updates.

    Production deployments inject ``OSNetStaffIdentifier`` from
    :mod:`vision.reid` (or let ``VisionEngine`` construct it from the ``reid``
    configuration section). This neutral implementation exists only so the
    engine can run with ReID explicitly disabled or in tests that do not care
    about staff identity.

    Implementations receive only due confirmed tracks, batched by zone/frame,
    with independently clipped BGR crops and full-frame xyxy boxes. They should
    return :class:`StaffObservation` values describing per-crop evidence;
    permanent commitment and hysteresis are handled by the engine's temporal
    identity resolver, not by the embedding model.
    """

    del request
    return {}


__all__ = ["identify_staff"]
