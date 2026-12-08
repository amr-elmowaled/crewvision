import json
import sys
from pathlib import Path
from types import SimpleNamespace

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from detector import RFDetrNanoDetector  # noqa: E402
from engine import VisionEngine  # noqa: E402


def output(*, class_id=None, class_name=None):
    data = {} if class_name is None else {"class_name": class_name}
    return SimpleNamespace(
        xyxy=[[1, 2, 11, 22], [30, 40, 50, 60]],
        confidence=[0.8, 0.2],
        class_id=class_id,
        data=data,
    )


def test_class_name_filters_person_and_keeps_low_confidence_for_tracker():
    detector = RFDetrNanoDetector(confidence_threshold=0.1, model=object())
    converted = detector._convert_output(
        output(class_name=["person", "chair"], class_id=[1, 62])
    )
    assert len(converted) == 1
    assert converted[0].confidence == 0.8


def test_class_id_fallback_and_person_only_metadata_free_output():
    detector = RFDetrNanoDetector(confidence_threshold=0.1, model=object())
    converted = detector._convert_output(output(class_id=[1, 62]))
    assert len(converted) == 1

    metadata_free = detector._convert_output(output())
    assert len(metadata_free) == 2


def test_detector_requests_low_threshold_so_second_bytetrack_round_can_run(tmp_path):
    config = {
        "zones": [{"zone_id": "z", "stream": 0, "frame_region": [0, 0, 100, 100]}],
        "tracking_low_threshold": 0.1,
        "tracking_high_threshold": 0.5,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    engine = VisionEngine(path)
    try:
        assert engine._detector.confidence_threshold == 0.1
        assert engine._detector.person_class_id == 1
    finally:
        engine.close()
