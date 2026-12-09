import sys
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from contracts import Detection  # noqa: E402
from tracker import ZoneTracker  # noqa: E402


def make_tracker(**overrides):
    options = {
        "low_threshold": 0.1,
        "high_threshold": 0.5,
        "matching_threshold": 0.65,
        "lost_seconds": 1.5,
        "min_hits": 2,
    }
    options.update(overrides)
    return ZoneTracker(**options)


def test_confirmation_id_continuity_and_short_occlusion():
    tracker = make_tracker(lost_seconds=1.0)
    detection = Detection((100.0, 100.0, 120.0, 180.0), 0.9)

    assert tracker.update([detection], 0.0) == []
    first = tracker.update([detection], 0.2)[0]
    track_id = first.track_id

    assert tracker.update([], 0.4) == []
    recovered = tracker.update([detection], 0.6)[0]
    assert recovered.track_id == track_id
    assert recovered.hit_count == 3


def test_new_local_id_after_long_loss_but_no_id_reuse():
    tracker = make_tracker(lost_seconds=0.5)
    detection = Detection((100.0, 100.0, 120.0, 180.0), 0.9)
    tracker.update([detection], 0.0)
    first = tracker.update([detection], 0.2)[0].track_id
    tracker.update([], 0.4)
    tracker.update([detection], 1.2)
    second = tracker.update([detection], 1.4)[0].track_id
    assert second != first

    again = tracker.update([], 1.5)
    assert again == []


def test_second_association_accepts_low_confidence_without_creating_id():
    tracker = make_tracker()
    box = (50.0, 50.0, 80.0, 130.0)
    tracker.update([Detection(box, 0.9)], 0.0)
    confirmed_id = tracker.update([Detection(box, 0.9)], 0.2)[0].track_id
    recovered = tracker.update([Detection(box, 0.2)], 0.4)[0]
    assert recovered.track_id == confirmed_id
    assert len(tracker.known_track_ids) == 1


def test_noisy_boxes_keep_stable_identity():
    tracker = make_tracker()
    box = [100.0, 100.0, 120.0, 180.0]
    tracker.update([Detection(tuple(box), 0.9)], 0.0)
    track_id = tracker.update([Detection(tuple(box), 0.9)], 0.2)[0].track_id
    for index in range(1, 8):
        shifted = [box[0] + index * 0.4, box[1], box[2] + index * 0.4, box[3]]
        result = tracker.update([Detection(tuple(shifted), 0.9)], 0.2 * (index + 1))
        assert len(result) == 1
        assert result[0].track_id == track_id


def test_cross_zone_isolation_and_shared_id_allocation():
    allocated = itertools_count = __import__("itertools").count(1)
    id_factory = lambda: next(allocated)  # noqa: E731
    zone_a = make_tracker()
    zone_b = make_tracker()
    zone_a._id_factory = id_factory
    zone_b._id_factory = id_factory
    detection = Detection((10.0, 10.0, 30.0, 80.0), 0.9)

    zone_a.update([detection], 0.0)
    zone_b.update([detection], 0.0)
    a_id = zone_a.update([detection], 0.2)[0].track_id
    b_id = zone_b.update([detection], 0.2)[0].track_id
    assert a_id != b_id
    assert itertools_count is allocated


def make_transition_tracker(**overrides):
    options = {
        "lost_seconds": 1.5,
        "transition_max_seconds": 1.5,
        "transition_regions": {"table-1": (0.0, 0.0, 300.0, 300.0)},
    }
    options.update(overrides)
    return make_tracker(**options)


def test_general_to_table_crop_transition_preserves_track_id():
    tracker = make_transition_tracker()
    standing = Detection(
        (100.0, 40.0, 140.0, 200.0), 0.9, source="rfdetr"
    )
    seated = Detection(
        (105.0, 180.0, 145.0, 220.0),
        0.9,
        source="table_yolo",
        table_id="table-1",
    )

    tracker.update([standing], 0.0)
    track_id = tracker.update([standing], 0.2)[0].track_id
    tracker.update([], 0.4)
    recovered = tracker.update([seated], 0.6)

    assert len(recovered) == 1
    assert recovered[0].track_id == track_id
    assert recovered[0].bbox == seated.bbox
    assert recovered[0].source == "table_yolo"
    assert recovered[0].table_id == "table-1"


def test_table_crop_to_general_transition_preserves_track_id():
    tracker = make_transition_tracker()
    seated = Detection(
        (105.0, 180.0, 145.0, 220.0),
        0.9,
        source="table_yolo",
        table_id="table-1",
    )
    standing = Detection(
        (100.0, 40.0, 140.0, 200.0), 0.9, source="rfdetr"
    )

    tracker.update([seated], 0.0)
    track_id = tracker.update([seated], 0.2)[0].track_id
    recovered = tracker.update([standing], 0.4)

    assert len(recovered) == 1
    assert recovered[0].track_id == track_id
    assert recovered[0].source == "rfdetr"
    assert recovered[0].table_id is None


def test_source_switch_without_table_transition_region_is_not_loosely_matched():
    tracker = make_tracker(min_hits=1)
    standing = Detection(
        (100.0, 40.0, 140.0, 200.0), 0.9, source="rfdetr"
    )
    seated = Detection(
        (105.0, 180.0, 145.0, 220.0),
        0.9,
        source="table_yolo",
        table_id="table-1",
    )

    first_id = tracker.update([standing], 0.0)[0].track_id
    tracker.update([], 0.2)
    recovered = tracker.update([seated], 0.4)

    assert len(recovered) == 1
    assert recovered[0].track_id != first_id


def test_invalid_detections_do_not_crash_tracker():
    tracker = make_tracker(min_hits=1)
    output = tracker.update(
        [
            Detection((float("nan"), 0, 1, 1), 0.9),
            Detection((0, 0, 1, 1), float("nan")),
            Detection((0, 0, 1, 1), 0.05),
            Detection((4, 4, 3, 3), 0.9),
        ],
        0.0,
    )
    assert output == []
