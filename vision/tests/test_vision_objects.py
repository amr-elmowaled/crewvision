import sys
from pathlib import Path

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from vision_objects import Scene, VPerson, VStaff, VTable  # noqa: E402


def test_scene_filters_people_including_staff_and_tables():
    customer = VPerson([1, 2], [3, 4], track_id=1)
    staff = VStaff([5, 6], [3, 4], track_id=2, staff_id="employee-2")
    table = VTable([0, 0], [10, 10], table_id="table-1", occupants=[1])
    scene = Scene("zone", 123.0, [customer, table, staff])

    assert scene.get_objects() == (customer, table, staff)
    assert scene.get_persons() == [customer, staff]
    assert scene.get_tables() == [table]
    assert scene.get_persons()[0].get_track_id() == 1
    assert scene.get_persons()[0].get_identity_state() == "unknown"
    assert staff.get_identity_state() == "staff"
    assert staff.get_staff_id() == "employee-2"
    assert table.is_occupied()
    assert table.get_occupants() == (1,)
    assert scene.get_timestamp() == 123.0
    assert scene.get_zone_id() == "zone"
