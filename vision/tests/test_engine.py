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

from contracts import Detection, StaffObservation  # noqa: E402
from engine import _SHUTDOWN_SENTINEL, VisionEngine, _PendingFrame  # noqa: E402
from vision_objects import Scene, VPerson, VStaff  # noqa: E402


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
        "reid": {
            "confirm_matches": 1,
            "confirm_window_seconds": 2.0,
            "switch_matches": 1,
            "clear_no_matches": 1,
            "nonstaff_no_matches": 2,
            "acquisition_interval_seconds": 0.25,
            "unknown_interval_seconds": 1.0,
            "known_refresh_interval_seconds": 3.0,
            "nonstaff_interval_seconds": 15.0,
            "failure_backoff_seconds": 2.0,
        },
        **overrides,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def make_engine(tmp_path, detector, buffer_limit=500, config_overrides=None, **callbacks):
    return VisionEngine(
        make_config(tmp_path, **(config_overrides or {})),
        buffer_limit=buffer_limit,
        detector=detector,
        identify_staff=callbacks.get("identify_staff", lambda request: {}),
    )


def frame(value=0):
    return np.full((100, 100, 3), value, dtype=np.uint8)


def process(engine, timestamp, image=None):
    zone = engine._zones[0]
    pending = _PendingFrame(frame=image if image is not None else frame(), timestamp=timestamp, sequence=1)
    return engine._process_zone(zone, pending)


def test_staff_handoff_receives_due_crops_and_emits_identity_state(tmp_path):
    identification_requests = []

    def identify_staff(request):
        identification_requests.append(request)
        track_id = request.people[0].track_id
        assert request.people[0].crop is not None
        assert request.people[0].crop.shape[0] > 0
        assert not request.people[0].crop.flags.writeable
        assert request.people[0].crop_color == "BGR"
        assert request.people[0].bbox_format == "xyxy"
        assert not hasattr(request, "frame")
        return [
            StaffObservation(
                track_id=track_id,
                decision="match",
                staff_id="employee-007",
                similarity=0.91,
                runner_up_similarity=0.42,
            )
        ]

    engine = make_engine(tmp_path, FakeDetector(), identify_staff=identify_staff)
    try:
        process(engine, 1.0)  # tentative: min_hits=2 not reached yet
        assert identification_requests == []
        scene = process(engine, 1.2)

        staff = [person for person in scene.get_persons() if isinstance(person, VStaff)]
        assert len(staff) == 1
        assert staff[0].get_staff_id() == "employee-007"
        assert staff[0].get_identity_state() == "staff"
        assert staff[0].get_identity_updated_at() == 1.2
        assert staff[0].get_confidence() == 0.95
        assert scene.get_tables() == []

        # The known-staff refresh is not due 0.2 seconds later, so no new
        # crop/request is produced for the retained identity.
        scene = process(engine, 1.4)
        assert len(identification_requests) == 1
        assert isinstance(scene.get_persons()[0], VStaff)

        id_request = identification_requests[-1]
        person = id_request.people[0]
        assert id_request.zone_id == "zone-a"
        assert id_request.timestamp == 1.2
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


def _fast_refresh_reid_config(**overrides):
    config = {
        "acquisition_interval_seconds": 0.25,
        "unknown_interval_seconds": 1.0,
        "known_refresh_interval_seconds": 1.0,
        "nonstaff_interval_seconds": 15.0,
        "confirm_matches": 1,
        "switch_matches": 1,
        "clear_no_matches": 1,
        "nonstaff_no_matches": 1,
        "failure_backoff_seconds": 2.0,
    }
    config.update(overrides)
    return config


def test_staff_identity_is_retained_on_omitted_reid_update(tmp_path):
    calls = []

    def scripted(request):
        calls.append(request)
        track_id = request.people[0].track_id
        if len(calls) == 1:
            return {track_id: "employee-1"}
        return {}  # omitted == indeterminate/no update

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        config_overrides={"reid": _fast_refresh_reid_config()},
        identify_staff=scripted,
    )
    try:
        process(engine, 1.0)
        first = process(engine, 1.2)
        assert isinstance(first.get_persons()[0], VStaff)

        refreshed = process(engine, 2.3)
        person = refreshed.get_persons()[0]
        assert isinstance(person, VStaff)
        assert person.get_staff_id() == "employee-1"
        assert len(calls) == 2
        assert calls[-1].people[0].previous_staff_id == "employee-1"
    finally:
        engine.close()


def test_staff_identity_is_cleared_only_after_explicit_no_match(tmp_path):
    calls = []

    def scripted(request):
        calls.append(request)
        track_id = request.people[0].track_id
        if len(calls) == 1:
            return {track_id: "employee-1"}
        return {track_id: None}

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        config_overrides={"reid": _fast_refresh_reid_config()},
        identify_staff=scripted,
    )
    try:
        process(engine, 1.0)
        assert isinstance(process(engine, 1.2).get_persons()[0], VStaff)

        cleared = process(engine, 2.3).get_persons()[0]
        assert isinstance(cleared, VPerson)
        assert not isinstance(cleared, VStaff)
        assert cleared.get_identity_state() == "non_staff"
        assert calls[-1].people[0].previous_staff_id == "employee-1"
    finally:
        engine.close()


def test_staff_acquisition_requires_repeated_matches_by_default(tmp_path):
    def always_match(request):
        return {
            request.people[0].track_id: "employee-2",
        }

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        config_overrides={
            "reid": _fast_refresh_reid_config(
                confirm_matches=2,
                confirm_window_seconds=2.0,
            )
        },
        identify_staff=always_match,
    )
    try:
        process(engine, 1.0)
        first = process(engine, 1.2).get_persons()[0]
        assert isinstance(first, VPerson)
        assert first.get_identity_state() == "unknown"

        second = process(engine, 1.5).get_persons()[0]
        assert isinstance(second, VStaff)
        assert second.get_staff_id() == "employee-2"
    finally:
        engine.close()


def test_reid_failure_is_fail_soft_and_scene_is_still_emitted(tmp_path):
    calls = []

    def flaky(request):
        calls.append(request)
        if len(calls) == 1:
            raise RuntimeError("synthetic OSNet failure")
        return {request.people[0].track_id: "employee-3"}

    engine = make_engine(
        tmp_path,
        FakeDetector(),
        config_overrides={"reid": _fast_refresh_reid_config()},
        identify_staff=flaky,
    )
    try:
        process(engine, 1.0)
        failed = process(engine, 1.2).get_persons()[0]
        assert isinstance(failed, VPerson)
        assert failed.get_identity_state() == "unknown"

        # Failure backoff is two seconds; keep the short-term track alive
        # with an intervening non-due frame, then retry successfully.
        process(engine, 2.0)
        recovered = process(engine, 3.3).get_persons()[0]
        assert isinstance(recovered, VStaff)
        assert recovered.get_staff_id() == "employee-3"
        assert len(calls) == 2
    finally:
        engine.close()


def test_engine_emits_person_only_scenes_without_table_objects(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    try:
        process(engine, 1.0)
        scene = process(engine, 1.2)
        assert scene.get_tables() == []
        assert len(scene.get_persons()) == 1
        assert isinstance(scene.get_persons()[0], VPerson)
        assert scene.get_persons()[0].get_identity_state() == "unknown"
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


def publish_and_process(engine, timestamp):
    zone = engine._zones[0]
    engine._publish_frame(zone, frame(), timestamp)
    return engine._process_zone(zone, engine._take_latest(zone))


def test_slow_processing_does_not_empty_the_scene(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    zone = engine._zones[0]
    try:
        track_ids = []
        for index in range(5):
            # Frames keep arriving every 0.2 s, but only every 2 s is processed.
            start = 1.0 + index * 2.0
            for step in range(10):
                engine._publish_frame(zone, frame(), start + step * 0.2)
            scene = engine._process_zone(zone, engine._take_latest(zone))
            track_ids.append([p.get_track_id() for p in scene.get_persons()])
        assert track_ids == [[], [1], [1], [1], [1]]
    finally:
        engine.close()


def test_stream_outage_still_resets_tracks(tmp_path):
    engine = make_engine(tmp_path, FakeDetector())
    try:
        publish_and_process(engine, 1.0)
        assert publish_and_process(engine, 1.2).get_persons()
        # No frames at all for 3 s: the old track must not be continued.
        assert publish_and_process(engine, 4.2).get_persons() == []
        assert publish_and_process(engine, 4.4).get_persons()[0].get_track_id() == 2
    finally:
        engine.close()
