import asyncio
import contextlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from contracts import Detection  # noqa: E402
from engine import _SHUTDOWN_SENTINEL, VisionEngine, _PendingFrame  # noqa: E402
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


def make_engine(tmp_path, detector, buffer_limit=500, **callbacks):
    return VisionEngine(
        make_config(tmp_path),
        buffer_limit=buffer_limit,
        detector=detector,
        detect_table_people=callbacks.get("detect_table_people", lambda request: {}),
        identify_staff=callbacks.get("identify_staff", lambda request: {}),
        detect_table_occupancy=callbacks.get("detect_table_occupancy", lambda request: {}),
    )


def frame(value=0):
    return np.full((100, 100, 3), value, dtype=np.uint8)


def process(engine, timestamp, image=None):
    zone = engine._zones[0]
    pending = _PendingFrame(frame=image if image is not None else frame(), timestamp=timestamp, sequence=1)
    return engine._process_zone(zone, pending)


def test_table_crop_callback_local_boxes_are_reconciled_with_general_detector(tmp_path):
    crop_requests = []

    def detect_table_people(request):
        crop_requests.append(request)
        assert request.frame_color == "BGR"
        assert not request.frame.flags.writeable
        assert [crop.table_id for crop in request.crops] == ["table-1", "table-2"]
        assert request.crops[0].coordinates == (0.0, 0.0)
        assert request.crops[0].dimensions == (50.0, 50.0)
        assert request.crops[0].image.shape == (50, 50, 3)
        assert not request.crops[0].image.flags.writeable
        assert request.crops[1].coordinates == (50.0, 50.0)
        return {
            "table-1": [Detection((10.0, 10.0, 30.0, 50.0), 0.9)],
            "unknown-table": [Detection((0.0, 0.0, 5.0, 5.0), 0.9)],
        }

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        detect_table_people=detect_table_people,
    )
    try:
        process(engine, 1.0)
        scene = process(engine, 1.2)

        assert crop_requests
        assert len(scene.get_persons()) == 1
        assert len(engine._zones[0].tracker.known_track_ids) == 1
    finally:
        engine.close()


def test_expanded_table_detection_region_translates_crop_local_boxes(tmp_path):
    class EmptyDetector:
        def detect(self, frame_bgr):
            return []

    def detect_table_people(request):
        assert len(request.crops) == 1
        crop = request.crops[0]
        assert crop.coordinates == (10.0, 10.0)
        assert crop.dimensions == (50.0, 50.0)
        assert crop.image.shape == (50, 50, 3)
        return {"table-1": [Detection((5.0, 6.0, 15.0, 26.0), 0.9)]}

    config_path = make_config(
        tmp_path,
        zones=[
            {
                "zone_id": "zone-a",
                "stream": "stream1",
                "frame_region": [0, 0, 100, 100],
                "tables": [
                    {
                        "table_id": "table-1",
                        "region": [40, 40, 20, 20],
                        "detection_region": [10, 10, 50, 50],
                    }
                ],
            }
        ],
        min_hits=1,
    )
    engine = VisionEngine(
        config_path,
        detector=EmptyDetector(),
        detect_table_people=detect_table_people,
        identify_staff=lambda request: {},
        detect_table_occupancy=lambda request: {},
    )
    try:
        scene = process(engine, 1.0)
        person = scene.get_persons()[0]
        assert person.get_coordinates() == [15.0, 16.0]
        assert person.get_dimensions() == [10.0, 20.0]
    finally:
        engine.close()


def test_current_occupant_track_is_emitted_for_only_one_table(tmp_path):
    def detect_table_occupancy(request):
        if not request.people:
            return {}
        track_id = request.people[0].track_id
        return {"table-1": [track_id], "table-2": [track_id], "table-1-copy": [track_id]}

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        detect_table_occupancy=detect_table_occupancy,
    )
    try:
        process(engine, 1.0)
        scene = process(engine, 1.2)
        tables = {table.get_id(): table for table in scene.get_tables()}

        assert len(tables["table-1"].get_occupants()) == 1
        assert tables["table-2"].get_occupants() == ()
    finally:
        engine.close()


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
    calls = []

    def scripted(request):
        calls.append(request)
        track_id = request.people[0].track_id
        if len(calls) == 1:
            return {track_id: "employee-1"}
        if len(calls) == 2:
            return {track_id: None}
        return {}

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
        assert len(calls) == 2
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


async def test_queue_bridge_drops_oldest_and_bounds_preloop_scenes(tmp_path):
    engine = VisionEngine(
        make_config(tmp_path),
        detector=FakeDetector(),
        buffer_limit=3,
    )

    # Emitted before create_stream() binds an event loop: the fallback queue
    # must be bounded and must drop old scenes rather than grow without limit.
    for index in range(5):
        engine._emit(Scene("zone", float(index), []))

    engine._register_scene_loop(asyncio.get_running_loop())
    assert engine.scenes_queue.qsize() == 3

    remaining = [
        engine.scenes_queue.get_nowait().get_timestamp() for _ in range(3)
    ]
    assert remaining == [2.0, 3.0, 4.0]
    assert engine.get_buffer_capacity() == 3

    engine.close()
    await asyncio.sleep(0)
    assert engine.scenes_queue.get_nowait() is _SHUTDOWN_SENTINEL


async def test_scene_emitted_from_worker_thread_reaches_async_queue(tmp_path):
    engine = make_engine(tmp_path, FakeDetector(), buffer_limit=5)
    engine._register_scene_loop(asyncio.get_running_loop())

    producer = threading.Thread(
        target=lambda: engine._emit(Scene("zone", 7.0, []))
    )
    producer.start()
    producer.join()

    scene = await asyncio.wait_for(engine.scenes_queue.get(), timeout=0.5)
    assert scene.get_timestamp() == 7.0
    assert engine.scenes_queue.qsize() == 0

    engine.close()
    await asyncio.sleep(0)
    assert engine.scenes_queue.get_nowait() is _SHUTDOWN_SENTINEL


async def test_cancelled_queue_getter_does_not_consume_or_hide_scene(tmp_path):
    engine = make_engine(tmp_path, FakeDetector(), buffer_limit=5)
    engine._register_scene_loop(asyncio.get_running_loop())

    cancelled_getter = asyncio.create_task(engine.scenes_queue.get())
    await asyncio.sleep(0)
    cancelled_getter.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await cancelled_getter

    engine._emit(Scene("zone", 11.0, []))
    await asyncio.sleep(0)

    scene = await asyncio.wait_for(engine.scenes_queue.get(), timeout=0.5)
    assert scene.get_timestamp() == 11.0
    engine.close()
    await asyncio.sleep(0)
    assert engine.scenes_queue.get_nowait() is _SHUTDOWN_SENTINEL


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
