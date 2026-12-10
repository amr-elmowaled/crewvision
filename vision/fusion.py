"""Source-aware, one-to-one reconciliation of same-frame person observations."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .contracts import TABLE_CROP_PERSON_SOURCE, BBoxXYXY, Detection
else:
    from contracts import TABLE_CROP_PERSON_SOURCE, BBoxXYXY, Detection


INF = 1e6
EPS = 1e-6


def _center(box: BBoxXYXY) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _metrics(a: BBoxXYXY, b: BBoxXYXY) -> tuple[float, float, float]:
    """Return IoU, intersection/smaller-area, and diagonal-normalized distance."""

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = a_area + b_area - intersection
    iou = intersection / union if union > EPS else 0.0
    smaller_area = min(a_area, b_area)
    containment = intersection / smaller_area if smaller_area > EPS else 0.0

    acx, acy = _center(a)
    bcx, bcy = _center(b)
    distance = math.hypot(acx - bcx, acy - bcy)
    a_diagonal = math.hypot(max(0.0, ax2 - ax1), max(0.0, ay2 - ay1))
    b_diagonal = math.hypot(max(0.0, bx2 - bx1), max(0.0, by2 - by1))
    center_distance = distance / max(1.0, a_diagonal, b_diagonal)
    return iou, containment, center_distance


def _duplicate_cost(
    a: Detection,
    b: Detection,
    *,
    iou_threshold: float,
    containment_threshold: float,
    center_threshold: float,
) -> float:
    iou, containment, center_distance = _metrics(a.bbox, b.bbox)
    if center_distance > center_threshold:
        return INF
    if iou < iou_threshold and containment < containment_threshold:
        return INF

    # IoU handles similar boxes; containment handles full-body/partial-body
    # pairs. Center distance prevents containment-only matches across a table.
    return (
        0.45 * (1.0 - iou)
        + 0.35 * (1.0 - containment)
        + 0.20 * min(1.0, center_distance / max(EPS, center_threshold))
    )


def _merge_pair(existing: Detection, incoming: Detection) -> Detection:
    """Keep general geometry/scores and crop provenance on cross-model matches."""

    if (
        existing.source == TABLE_CROP_PERSON_SOURCE
        and incoming.source == TABLE_CROP_PERSON_SOURCE
    ):
        # Overlapping crop groups still reconcile to the more confident crop.
        primary = existing if existing.confidence >= incoming.confidence else incoming
        alternate = incoming if primary is existing else existing
        return Detection(
            bbox=primary.bbox,
            confidence=float(primary.confidence),
            source=primary.source,
            table_id=(
                primary.table_id
                if primary.table_id is not None
                else alternate.table_id
            ),
            corroborated=True,
        )

    if existing.source == TABLE_CROP_PERSON_SOURCE:
        general = incoming
        crop = existing
    else:
        general = existing
        crop = incoming

    # Crop support must not demote a good RF-DETR observation or replace its
    # full-body box. Keep crop source/table metadata for source-switch tracking.
    return Detection(
        bbox=general.bbox,
        confidence=float(general.confidence),
        source=crop.source,
        table_id=crop.table_id if crop.table_id is not None else general.table_id,
        corroborated=True,
    )


def reconcile_detections(
    general_detections: Sequence[Detection],
    table_detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.20,
    containment_threshold: float = 0.65,
    center_threshold: float = 0.75,
    table_crop_min_confidence: float = 0.5,
) -> list[Detection]:
    """Return one candidate per reconciled same-frame observation group.

    General detections are candidates initially. Each table-crop output group
    is then assigned one-to-one against existing candidates with Hungarian
    matching. Cross-model matches preserve the general bbox and confidence,
    while crop source/table metadata records corroboration. Unmatched crop
    detections are added only at ``table_crop_min_confidence`` or above. A
    candidate can absorb another detection from a different overlapping crop,
    which handles crop/crop duplicates without transitive matching within one
    crowded crop.

    Detector-internal NMS remains the responsibility of each detector callback.
    This function only reconciles outputs; it does not assign track identities.
    """

    thresholds = (iou_threshold, containment_threshold, center_threshold)
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError("fusion IoU, containment, and center thresholds must be in [0, 1]")
    if iou_threshold == 0.0 and containment_threshold == 0.0:
        raise ValueError("at least one fusion overlap threshold must be positive")
    if not math.isfinite(table_crop_min_confidence) or not (
        0.0 <= table_crop_min_confidence <= 1.0
    ):
        raise ValueError("table_crop_min_confidence must be in [0, 1]")

    candidates = list(general_detections)
    general_indices = set(range(len(candidates)))
    merged_general_indices: set[int] = set()
    groups: dict[Hashable | None, list[Detection]] = {}
    for detection in table_detections:
        # The engine always supplies table_id. None remains a valid fallback
        # group for isolated use of this pure reconciliation function.
        groups.setdefault(detection.table_id, []).append(detection)

    for group in groups.values():
        if not candidates:
            candidates.extend(
                detection
                for detection in group
                if detection.confidence >= table_crop_min_confidence
            )
            continue

        costs = np.full((len(candidates), len(group)), INF, dtype=float)
        for row, candidate in enumerate(candidates):
            for column, detection in enumerate(group):
                costs[row, column] = _duplicate_cost(
                    candidate,
                    detection,
                    iou_threshold=iou_threshold,
                    containment_threshold=containment_threshold,
                    center_threshold=center_threshold,
                )

        rows, columns = linear_sum_assignment(costs)
        matched_columns: set[int] = set()
        for row, column in zip(rows, columns):
            if costs[row, column] >= INF / 2.0 or not math.isfinite(costs[row, column]):
                continue
            row_index = int(row)
            column_index = int(column)
            if row_index in merged_general_indices:
                # A general observation already corroborated by one crop keeps
                # its bbox/confidence when an overlapping crop also matches.
                existing = candidates[row_index]
                incoming = group[column_index]
                candidates[row_index] = Detection(
                    bbox=existing.bbox,
                    confidence=float(existing.confidence),
                    source=existing.source,
                    table_id=(
                        existing.table_id
                        if existing.table_id is not None
                        else incoming.table_id
                    ),
                    corroborated=True,
                )
            else:
                candidates[row_index] = _merge_pair(
                    candidates[row_index], group[column_index]
                )
                if row_index in general_indices:
                    merged_general_indices.add(row_index)
            matched_columns.add(column_index)

        candidates.extend(
            detection
            for index, detection in enumerate(group)
            if index not in matched_columns
            and detection.confidence >= table_crop_min_confidence
        )

    return candidates
