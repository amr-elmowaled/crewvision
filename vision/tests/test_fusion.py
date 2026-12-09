import sys
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from contracts import TABLE_CROP_PERSON_SOURCE, Detection, GENERAL_PERSON_SOURCE  # noqa: E402
from fusion import reconcile_detections  # noqa: E402


def general(box, confidence=0.9):
    return Detection(box, confidence, source=GENERAL_PERSON_SOURCE)


def table(box, table_id="table-1", confidence=0.8):
    return Detection(
        box,
        confidence,
        source=TABLE_CROP_PERSON_SOURCE,
        table_id=table_id,
    )


def test_identical_general_and_crop_boxes_reconcile_to_one_observation():
    box = (10.0, 10.0, 30.0, 70.0)

    result = reconcile_detections([general(box)], [table(box)])

    assert len(result) == 1
    assert result[0].bbox == box
    assert result[0].source == TABLE_CROP_PERSON_SOURCE
    assert result[0].table_id == "table-1"
    assert result[0].corroborated


def test_contained_seated_box_reconciles_with_full_body_box():
    standing = (100.0, 100.0, 140.0, 300.0)
    seated = (105.0, 180.0, 145.0, 260.0)

    result = reconcile_detections([general(standing)], [table(seated)])

    assert len(result) == 1
    assert result[0].bbox == seated


def test_adjacent_people_at_a_table_are_not_merged():
    first = (10.0, 40.0, 30.0, 90.0)
    second = (45.0, 40.0, 65.0, 90.0)

    result = reconcile_detections([general(first)], [table(second)])

    assert [detection.bbox for detection in result] == [first, second]
    assert not result[0].corroborated
    assert not result[1].corroborated


def test_overlapping_crop_groups_do_not_duplicate_one_person():
    box = (20.0, 20.0, 40.0, 80.0)

    result = reconcile_detections(
        [],
        [table(box, "table-1"), table(box, "table-2")],
    )

    assert len(result) == 1
    assert result[0].corroborated


def test_two_people_in_one_crop_match_two_general_candidates_one_to_one():
    first = (10.0, 10.0, 30.0, 80.0)
    second = (60.0, 10.0, 80.0, 80.0)

    result = reconcile_detections(
        [general(first), general(second)],
        [table(second), table(first)],
    )

    assert len(result) == 2
    assert {detection.bbox for detection in result} == {first, second}
    assert all(detection.corroborated for detection in result)
