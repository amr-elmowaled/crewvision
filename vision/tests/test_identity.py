import sys
from pathlib import Path

import pytest

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from contracts import StaffObservation  # noqa: E402
from identity import ReIDPolicy, StaffIdentityResolver  # noqa: E402


def observation(track_id, decision, staff_id=None, similarity=None):
    return StaffObservation(
        track_id=track_id,
        decision=decision,
        staff_id=staff_id,
        similarity=similarity,
    )


def test_acquisition_requires_repeated_matches_within_window():
    resolver = StaffIdentityResolver()
    resolver.touch("zone-a", 7, 1.0)

    resolver.apply_observations(
        "zone-a",
        1.0,
        [observation(7, "match", "ST-001", 0.8)],
        [7],
    )
    snapshot = resolver.snapshot("zone-a", 7)
    assert snapshot.staff_id is None
    assert snapshot.identity_state == "unknown"
    assert not resolver.is_due("zone-a", 7, 1.1)
    assert resolver.is_due("zone-a", 7, 1.3)

    resolver.apply_observations(
        "zone-a",
        1.3,
        [observation(7, "match", "ST-001", 0.82)],
        [7],
    )
    snapshot = resolver.snapshot("zone-a", 7)
    assert snapshot.staff_id == "ST-001"
    assert snapshot.identity_state == "staff"
    assert snapshot.last_decision_at == 1.3


def test_indeterminate_and_single_no_match_do_not_clear_committed_staff():
    resolver = StaffIdentityResolver(
        ReIDPolicy(confirm_matches=1, switch_matches=1, clear_no_matches=3)
    )
    resolver.apply_observations(
        "zone-a", 1.0, [observation(1, "match", "ST-001", 0.9)], [1]
    )
    assert resolver.snapshot("zone-a", 1).staff_id == "ST-001"

    resolver.apply_observations(
        "zone-a", 2.0, [observation(1, "indeterminate")], [1]
    )
    assert resolver.snapshot("zone-a", 1).staff_id == "ST-001"

    resolver.apply_observations("zone-a", 3.0, [observation(1, "no_match")], [1])
    assert resolver.snapshot("zone-a", 1).identity_state == "staff"


def test_staff_switch_requires_configured_sustained_evidence():
    resolver = StaffIdentityResolver(
        ReIDPolicy(confirm_matches=1, switch_matches=3, clear_no_matches=10)
    )
    resolver.apply_observations(
        "zone-a", 1.0, [observation(1, "match", "ST-001", 0.9)], [1]
    )

    for timestamp in (2.0, 2.25):
        resolver.apply_observations(
            "zone-a",
            timestamp,
            [observation(1, "match", "ST-002", 0.95)],
            [1],
        )
        assert resolver.snapshot("zone-a", 1).staff_id == "ST-001"

    resolver.apply_observations(
        "zone-a", 2.5, [observation(1, "match", "ST-002", 0.95)], [1]
    )
    assert resolver.snapshot("zone-a", 1).staff_id == "ST-002"


def test_repeated_valid_no_matches_classify_track_as_non_staff():
    resolver = StaffIdentityResolver()
    for timestamp in (1.0, 2.0):
        resolver.apply_observations(
            "zone-a", timestamp, [observation(4, "no_match")], [4]
        )
        assert resolver.snapshot("zone-a", 4).identity_state == "unknown"

    resolver.apply_observations(
        "zone-a", 3.0, [observation(4, "no_match")], [4]
    )
    snapshot = resolver.snapshot("zone-a", 4)
    assert snapshot.identity_state == "non_staff"
    assert snapshot.last_decision_at == 3.0
    assert not resolver.is_due("zone-a", 4, 10.0)


def test_same_staff_cannot_be_committed_to_two_tracks_in_one_zone():
    resolver = StaffIdentityResolver(
        ReIDPolicy(confirm_matches=1, switch_matches=1)
    )
    resolver.apply_observations(
        "zone-a", 1.0, [observation(1, "match", "ST-001", 0.9)], [1]
    )
    resolver.apply_observations(
        "zone-a", 1.1, [observation(2, "match", "ST-001", 0.99)], [2]
    )
    assert resolver.snapshot("zone-a", 1).staff_id == "ST-001"
    assert resolver.snapshot("zone-a", 2).identity_state == "unknown"

    # The same permanent employee may be observed in another zone; zone is
    # matching context, not a separate employee identity namespace.
    resolver.apply_observations(
        "zone-b", 1.2, [observation(3, "match", "ST-001", 0.85)], [3]
    )
    assert resolver.snapshot("zone-b", 3).staff_id == "ST-001"


def test_record_failure_backs_off_without_changing_identity():
    resolver = StaffIdentityResolver()
    resolver.record_failure("zone-a", 9, 10.0)
    assert resolver.snapshot("zone-a", 9).identity_state == "unknown"
    assert not resolver.is_due("zone-a", 9, 11.9)
    assert resolver.is_due("zone-a", 9, 12.1)


def test_gallery_reload_helpers_invalidate_removed_and_requeue_nonstaff():
    resolver = StaffIdentityResolver(
        ReIDPolicy(confirm_matches=1, nonstaff_no_matches=1)
    )
    resolver.apply_observations(
        "zone-a", 1.0, [observation(1, "match", "ST-001", 0.9)], [1]
    )
    resolver.apply_observations("zone-a", 1.0, [observation(2, "no_match")], [2])
    assert resolver.snapshot("zone-a", 2).identity_state == "non_staff"
    assert not resolver.is_due("zone-a", 2, 2.0)

    resolver.invalidate_staff_id("ST-001", 5.0)
    snapshot = resolver.snapshot("zone-a", 1)
    assert snapshot.identity_state == "unknown"
    assert snapshot.staff_id is None
    assert resolver.is_due("zone-a", 1, 5.0)

    resolver.requeue_nonstaff(5.0)
    assert resolver.is_due("zone-a", 2, 5.0)


def test_policy_rejects_invalid_counts():
    with pytest.raises(ValueError):
        ReIDPolicy(confirm_matches=0)


def run_scheduled(resolver, truth, start, frames=100):
    """Feed matches at 5 FPS, only when the scheduler says a track is due."""

    for index in range(frames):
        ts = start + index * 0.2
        for track_id in truth:
            resolver.touch("zone-a", track_id, ts)
        due = [t for t in truth if resolver.is_due("zone-a", t, ts)]
        resolver.apply_observations(
            "zone-a", ts, [observation(t, "match", truth[t], 0.9) for t in due], due
        )
        committed = [resolver.snapshot("zone-a", t).staff_id for t in truth]
        known = [staff_id for staff_id in committed if staff_id is not None]
        assert len(known) == len(set(known)), "one employee on two tracks"


@pytest.mark.parametrize(
    "wrong",
    [
        {1: "ST-002", 2: "ST-001"},
        {1: "ST-002", 2: "ST-003", 3: "ST-001"},
    ],
)
def test_tracks_holding_each_others_ids_are_corrected(wrong):
    resolver = StaffIdentityResolver()
    right = {track_id: f"ST-00{track_id}" for track_id in wrong}
    run_scheduled(resolver, wrong, 0.0)
    run_scheduled(resolver, right, 20.0)
    assert {t: resolver.snapshot("zone-a", t).staff_id for t in right} == right


def test_one_sided_claim_cannot_take_an_owned_id():
    resolver = StaffIdentityResolver()
    run_scheduled(resolver, {1: "ST-001", 2: "ST-002"}, 0.0)
    run_scheduled(resolver, {1: "ST-001", 2: "ST-001"}, 20.0)
    assert resolver.snapshot("zone-a", 1).staff_id == "ST-001"
    assert resolver.snapshot("zone-a", 2).staff_id == "ST-002"
