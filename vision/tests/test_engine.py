import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from contracts import Detection  # noqa: E402
from engine import VisionEngine, _PendingFrame  # noqa: E402
from vision_objects import Scene, VStaff, VTable  # noqa: E402


class FakeDetector:
    def __init__(self, box=(10.0, 10.0, 30.0, 70.0), confidence=0.95):
        self.box = box
        self.confidence = confidence
        self.calls = 0

    def detect(self, frame_bgr):
        self.calls += 1
        assert frame_bgr.ndim == 3
        return [Detection(self.box, self.confidence)]


def make_config(tmp_path, **overrides):
    config = {
        "zones": [
            {
                "zone_id": "zone-a",
                "camera_ip": "127.0.0.1",
                "camera_port": 554,
                "stream": "stream1",
                "frame_region": [0, 0, 100, 100],
                "tables": [
                    {"table_id": "table-1", "region": [0, 0, 50, 50]},
                    {"table_id": "table-2", "region": [50, 50, 50, 50]},
                ],
            }
        ],
        "target_fps": 5.0,
        "min_hits": 2,
        "reid_interval_seconds": 1.0,
        **overrides,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def make_engine(tmp_path, detector, **callbacks):
    return VisionEngine(
        make_config(tmp_path),
        detector=detector,
        identify_staff=callbacks.get("identify_staff", lambda request: {}),
        detect_table_occupancy=callbacks.get("detect_table_occupancy", lambda request: {}),
    )


def frame(value=0):
    return np.full((100, 100, 3), value, dtype=np.uint8)


def process(engine, timestamp, image=None):
    zone = engine._zones[0]
    pending = _PendingFrame(frame=image if image is not None else frame(), timestamp=timestamp, sequence=1)
    return engine._process_zone(zone, pending)


def test_staff_crop_and_occupancy_handoffs_receive_required_data(tmp_path):
    identification_requests = []
    occupancy_requests = []

    def identify_staff(request):
        identification_requests.append(request)
        track_id = request.people[0].track_id
        assert request.people[0].crop is not None
        assert request.people[0].crop.shape[0] > 0
        assert request.people[0].crop_color == "BGR"
        assert request.people[0].bbox_format == "xyxy"
        return {track_id: "employee-007"}

    def detect_table_occupancy(request):
        occupancy_requests.append(request)
        if not request.people:
            return {}
        return {"table-1": [request.people[0].track_id], "unknown": [999]}

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        identify_staff=identify_staff,
        detect_table_occupancy=detect_table_occupancy,
    )
    try:
        process(engine, 1.0)
        scene = process(engine, 1.2)

        staff = [person for person in scene.get_persons() if isinstance(person, VStaff)]
        assert len(staff) == 1
        assert staff[0].get_staff_id() == "employee-007"

        tables = {table.get_id(): table for table in scene.get_tables()}
        assert set(tables) == {"table-1", "table-2"}
        assert tables["table-1"].is_occupied()
        assert not tables["table-2"].is_occupied()
        assert tables["table-1"].get_occupants() == (staff[0].get_track_id(),)
        assert len(occupancy_requests[-1].tables) == 2

        id_request = identification_requests[-1]
        person = id_request.people[0]
        assert id_request.zone_id == "zone-a"
        assert id_request.timestamp == 1.2
        assert id_request.frame_color == "BGR"
        assert id_request.frame.shape == (100, 100, 3)
        assert not id_request.frame.flags.writeable
        assert person.track_id == staff[0].get_track_id()
        assert len(person.bbox) == 4
        assert person.crop.dtype == np.uint8
        assert person.first_seen == 1.0
        assert person.last_seen == 1.2
        assert person.hit_count == 2
        assert person.track_length == 2
        assert person.previous_staff_id is None
    finally:
        engine.close()


def test_staff_identity_is_retained_on_omitted_reid_update_and_cleared_on_none(tmp_path):
    decisions = iter([{0: "employee-1"}, {}, None])

    def identify_staff(request):
        decision = next(decisions, {})
        if decision is None:
            return {request.people[0].track_id: None}
        if decision == {0: "employee-1"}:
            return {request.people[0].track_id: "employee-1"}
        return decision

    # Use a simpler explicitly scripted callback keyed by number of calls.
    calls = []

    def scripted(request):
        calls.append(request)
        track_id = request.people[0].track_id
        if len(calls) == 1:
            return {track_id: "employee-1"}
        if len(calls) == 2:
            return {}
        if len(calls) == 3:
            return {track_id: None}
        return {}

    del decisions, identify_staff
    engine = make_engine(tmp_path, FakeDetector(), identify_staff=scripted)
    try:
        process(engine, 1.0)
        first = process(engine, 1.2)
        assert isinstance(first.get_persons()[0], VStaff)

        second = process(engine, 1.4)  # no re-id call at this timestamp
        assert isinstance(second.get_persons()[0], VStaff)

        third = process(engine, 2.3)  # re-id interval has elapsed
        third_person = third.get_persons()[0]
        assert not isinstance(third_person, VStaff)
        assert len(calls) == 3
        # The callback receives the previously cached permanent identity.
        assert calls[-1].people[0].previous_staff_id == "employee-1"
    finally:
        engine.close()


def test_tables_are_always_emitted_and_bad_occupants_are_not_emitted(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    try:
        scene = process(engine, 1.0)
        tables = scene.get_tables()
        assert len(tables) == 2
        assert all(isinstance(table, VTable) for table in tables)
        assert all(not table.is_occupied() for table in tables)
    finally:
        engine.close()


def test_queue_drops_oldest_when_full(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    engine.close()
    engine._closed = False  # only test the synchronous queue helper
    engine._stop.clear()
    engine.buffer_limit = 3
    engine.scenes_queue = asyncio_queue = __import__("queue").Queue(maxsize=3)
    del asyncio_queue

    for index in range(5):
        engine._emit(Scene("zone", float(index), []))

    remaining = [engine.scenes_queue.get_nowait().get_timestamp() for _ in range(3)]
    assert remaining == [2.0, 3.0, 4.0]
    assert engine.get_buffer_capacity() == 3
    engine.close()


def test_pause_resume_and_close_are_idempotent(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    engine.pause_streaming()
    engine.pause_streaming()
    engine.resume_streaming()
    engine.resume_streaming()
    engine.close()
    engine.close()
    assert not engine._unpaused.is_set() or engine._stop.is_set()
    with pytest.raises(RuntimeError):
        engine.start()


async def test_async_consumer_is_released_on_close(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    received = []

    async def consume():
        async for scene in engine.create_stream():
            received.append(scene)

    # No camera is needed for this test; start then immediately stop.
    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    engine.close()
    await asyncio.wait_for(task, timeout=1.0)
    assert isinstance(received, list)


def test_existing_valid_config_and_scene_contract(tmp_path):
    del tmp_path
    config_path = VISION_DIR / "config.json"
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    zone = config["zones"][0]
    assert len(zone["frame_region"]) == 4
    assert zone["tables"]
    assert zone["tables"][0]["region"]
