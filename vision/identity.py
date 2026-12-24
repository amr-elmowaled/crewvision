"""Temporal staff-identity resolution for short-term vision tracks.

The ReID model returns evidence for individual crops. This module owns the
separate policy that converts that evidence into a committed identity for a
track: repeated matches are required to acquire or switch an employee,
poor-quality observations do not erase a committed identity, and sustained
valid no-match evidence is required to clear one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Hashable, Iterable, Optional, Sequence

if __package__:
    from .contracts import StaffObservation
else:
    from contracts import StaffObservation


@dataclass(frozen=True)
class ReIDPolicy:
    """Intervals and hysteresis used by the scheduler/resolver."""

    acquisition_interval_seconds: float = 0.25
    unknown_interval_seconds: float = 1.0
    known_refresh_interval_seconds: float = 3.0
    nonstaff_interval_seconds: float = 15.0
    indeterminate_retry_seconds: float = 0.5
    failure_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 10.0
    confirm_matches: int = 2
    confirm_window_seconds: float = 2.0
    switch_matches: int = 3
    clear_no_matches: int = 3
    nonstaff_no_matches: int = 3
    assignment_grace_seconds: float = 2.0

    def __post_init__(self) -> None:
        intervals = (
            self.acquisition_interval_seconds,
            self.unknown_interval_seconds,
            self.known_refresh_interval_seconds,
            self.nonstaff_interval_seconds,
            self.indeterminate_retry_seconds,
            self.failure_backoff_seconds,
            self.max_backoff_seconds,
            self.confirm_window_seconds,
            self.assignment_grace_seconds,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in intervals):
            raise ValueError("ReID intervals must be finite and non-negative")
        counts = (
            self.confirm_matches,
            self.switch_matches,
            self.clear_no_matches,
            self.nonstaff_no_matches,
        )
        if any(isinstance(value, bool) or value < 1 for value in counts):
            raise ValueError("ReID match counts must be positive integers")


@dataclass(frozen=True)
class IdentitySnapshot:
    """Committed identity visible to the engine for one track."""

    staff_id: Optional[str]
    identity_state: str
    last_decision_at: Optional[float]
    previous_staff_id: Optional[str] = None


@dataclass
class TrackIdentityState:
    zone_id: Hashable
    track_id: int
    staff_id: Optional[str] = None
    identity_state: str = "unknown"
    pending_staff_id: Optional[str] = None
    pending_timestamps: list[float] = field(default_factory=list)
    no_match_streak: int = 0
    indeterminate_streak: int = 0
    failure_streak: int = 0
    last_attempt_at: Optional[float] = None
    last_decision_at: Optional[float] = None
    last_seen_at: Optional[float] = None
    next_due_at: float = 0.0


_UNKNOWN_SNAPSHOT = IdentitySnapshot(
    staff_id=None,
    identity_state="unknown",
    last_decision_at=None,
    previous_staff_id=None,
)


class StaffIdentityResolver:
    """Scheduler and hysteresis owner for permanent staff identities."""

    def __init__(self, policy: Optional[ReIDPolicy] = None) -> None:
        self.policy = policy or ReIDPolicy()
        self._states: dict[tuple[Hashable, int], TrackIdentityState] = {}

    def reset(self) -> None:
        self._states.clear()

    def touch(
        self, zone_id: Hashable, track_id: int, timestamp: float
    ) -> IdentitySnapshot:
        state = self._state_for(zone_id, track_id)
        state.last_seen_at = float(timestamp)
        return self._snapshot(state)

    def snapshot(self, zone_id: Hashable, track_id: int) -> IdentitySnapshot:
        state = self._states.get((zone_id, int(track_id)))
        if state is None:
            return _UNKNOWN_SNAPSHOT
        return self._snapshot(state)

    def is_due(self, zone_id: Hashable, track_id: int, timestamp: float) -> bool:
        state = self._states.get((zone_id, int(track_id)))
        if state is None:
            return True
        return float(timestamp) >= state.next_due_at

    def record_failure(
        self, zone_id: Hashable, track_id: int, timestamp: float
    ) -> IdentitySnapshot:
        state = self._state_for(zone_id, track_id)
        ts = float(timestamp)
        state.last_seen_at = ts
        state.last_attempt_at = ts
        state.failure_streak += 1
        state.indeterminate_streak += 1
        delay = self._backoff(
            self.policy.failure_backoff_seconds, state.failure_streak
        )
        state.next_due_at = ts + delay
        return self._snapshot(state)

    def apply_observations(
        self,
        zone_id: Hashable,
        timestamp: float,
        observations: Sequence[StaffObservation],
        attempted_track_ids: Iterable[int],
    ) -> None:
        """Apply one batch of observations for tracks attempted in this frame."""

        ts = float(timestamp)
        attempted = [int(track_id) for track_id in attempted_track_ids]
        attempted_set = set(attempted)

        by_track: dict[int, StaffObservation] = {}
        ordered_observations = sorted(
            observations,
            key=lambda item: (
                0 if item.decision == "match" else 1,
                -(item.similarity if item.similarity is not None else -math.inf),
            ),
        )
        for observation in ordered_observations:
            track_id = int(observation.track_id)
            if track_id in attempted_set and track_id not in by_track:
                by_track[track_id] = observation

        # Process confident matches first so duplicate staff candidates are
        # allocated deterministically by observation strength.
        processing_order: list[int] = []
        for observation in ordered_observations:
            track_id = int(observation.track_id)
            if track_id in attempted_set and track_id not in processing_order:
                processing_order.append(track_id)
        for track_id in attempted:
            if track_id not in processing_order:
                processing_order.append(track_id)

        for track_id in processing_order:
            state = self._state_for(zone_id, track_id)
            state.last_seen_at = ts
            state.last_attempt_at = ts
            state.failure_streak = 0
            observation = by_track.get(track_id)
            if observation is None:
                self._apply_indeterminate(state, ts)
            elif observation.decision == "match":
                self._apply_match(state, observation, ts)
            elif observation.decision == "no_match":
                self._apply_no_match(state, ts)
            else:
                self._apply_indeterminate(state, ts)

    def invalidate_staff_id(self, staff_id: str, timestamp: float) -> None:
        """Clear committed assignments for an employee removed from a gallery."""

        ts = float(timestamp)
        for state in self._states.values():
            if state.identity_state == "staff" and state.staff_id == staff_id:
                state.staff_id = None
                state.identity_state = "unknown"
                self._clear_pending(state)
                state.no_match_streak = 0
                state.last_decision_at = ts
                state.next_due_at = ts

    def requeue_nonstaff(self, timestamp: float) -> None:
        """Make settled non-staff tracks eligible for another ReID attempt."""

        ts = float(timestamp)
        for state in self._states.values():
            if state.identity_state == "non_staff":
                state.next_due_at = min(state.next_due_at, ts)

    def prune(
        self,
        zone_id: Hashable,
        active_track_ids: Iterable[int],
        timestamp: float,
        retention_seconds: float,
    ) -> None:
        active = {int(track_id) for track_id in active_track_ids}
        ts = float(timestamp)
        for key, state in list(self._states.items()):
            state_zone, track_id = key
            if state_zone != zone_id or track_id in active:
                continue
            if state.last_seen_at is not None and ts - state.last_seen_at > retention_seconds:
                del self._states[key]

    def _state_for(self, zone_id: Hashable, track_id: int) -> TrackIdentityState:
        key = (zone_id, int(track_id))
        state = self._states.get(key)
        if state is None:
            state = TrackIdentityState(zone_id=zone_id, track_id=int(track_id))
            self._states[key] = state
        return state

    @staticmethod
    def _snapshot(state: TrackIdentityState) -> IdentitySnapshot:
        staff_id = state.staff_id if state.identity_state == "staff" else None
        if staff_id is not None:
            public_state = "staff"
        elif state.pending_staff_id is not None:
            public_state = "unknown"
        else:
            public_state = state.identity_state
        return IdentitySnapshot(
            staff_id=staff_id,
            identity_state=public_state,
            last_decision_at=state.last_decision_at,
            previous_staff_id=staff_id,
        )

    def _apply_match(
        self, state: TrackIdentityState, observation: StaffObservation, ts: float
    ) -> None:
        candidate = observation.staff_id
        if not isinstance(candidate, str) or not candidate.strip():
            self._apply_indeterminate(state, ts)
            return
        candidate = candidate.strip()
        state.indeterminate_streak = 0

        committed = state.staff_id if state.identity_state == "staff" else None
        if candidate == committed:
            state.no_match_streak = 0
            self._clear_pending(state)
            state.last_decision_at = ts
            self._schedule_after_decision(state, ts)
            return

        # Evidence is collected even while another track owns the candidate;
        # otherwise two tracks holding each other's ID could never recover.
        if state.pending_staff_id != candidate:
            state.pending_staff_id = candidate
            state.pending_timestamps = [ts]
        else:
            state.pending_timestamps.append(ts)

        state.no_match_streak = 0
        if self._is_ready(state, ts):
            if self._owner_of(candidate, state, ts) is None:
                self._commit(state, ts)
                return
            cycle = self._swap_cycle(state, ts)
            if cycle:
                for member in cycle:
                    self._commit(member, ts)
                return
        state.next_due_at = ts + self.policy.acquisition_interval_seconds

    def _is_ready(self, state: TrackIdentityState, ts: float) -> bool:
        """Whether the pending candidate has enough recent matches."""

        if state.pending_staff_id is None:
            return False
        cutoff = ts - self.policy.confirm_window_seconds
        state.pending_timestamps = [
            item for item in state.pending_timestamps if item >= cutoff
        ]
        required = (
            self.policy.switch_matches
            if state.identity_state == "staff"
            else self.policy.confirm_matches
        )
        return len(state.pending_timestamps) >= required

    def _commit(self, state: TrackIdentityState, ts: float) -> None:
        state.staff_id = state.pending_staff_id
        state.identity_state = "staff"
        self._clear_pending(state)
        state.last_decision_at = ts
        self._schedule_after_decision(state, ts)

    def _swap_cycle(
        self, state: TrackIdentityState, ts: float
    ) -> Optional[list[TrackIdentityState]]:
        """Tracks that are all ready to take each other's IDs, or ``None``."""

        cycle = [state]
        while True:
            owner = self._owner_of(cycle[-1].pending_staff_id, cycle[-1], ts)
            if owner is state:
                return cycle
            if owner is None or owner in cycle or not self._is_ready(owner, ts):
                return None
            cycle.append(owner)

    def _apply_no_match(self, state: TrackIdentityState, ts: float) -> None:
        state.indeterminate_streak = 0
        self._clear_pending(state)
        state.no_match_streak += 1

        if state.identity_state == "staff":
            if state.no_match_streak >= self.policy.clear_no_matches:
                state.staff_id = None
                state.identity_state = "non_staff"
                state.last_decision_at = ts
                state.next_due_at = ts + self.policy.nonstaff_interval_seconds
            else:
                # Retain through a short disagreement window, but recheck
                # sooner than the ordinary known-staff refresh.
                state.next_due_at = ts + self.policy.unknown_interval_seconds
            return

        if state.identity_state != "non_staff" and (
            state.no_match_streak >= self.policy.nonstaff_no_matches
        ):
            state.identity_state = "non_staff"
            state.last_decision_at = ts

        if state.identity_state == "non_staff":
            state.next_due_at = ts + self.policy.nonstaff_interval_seconds
        else:
            state.next_due_at = ts + self.policy.unknown_interval_seconds

    def _apply_indeterminate(
        self,
        state: TrackIdentityState,
        ts: float,
        *,
        retry_interval: Optional[float] = None,
    ) -> None:
        state.indeterminate_streak += 1
        if retry_interval is None:
            delay = self._backoff(
                self.policy.indeterminate_retry_seconds,
                state.indeterminate_streak,
            )
        else:
            delay = float(retry_interval)
        state.next_due_at = ts + delay

    def _schedule_after_decision(self, state: TrackIdentityState, ts: float) -> None:
        if state.pending_staff_id is not None:
            state.next_due_at = ts + self.policy.acquisition_interval_seconds
        elif state.identity_state == "staff":
            state.next_due_at = ts + self.policy.known_refresh_interval_seconds
        elif state.identity_state == "non_staff":
            state.next_due_at = ts + self.policy.nonstaff_interval_seconds
        else:
            state.next_due_at = ts + self.policy.unknown_interval_seconds

    def _backoff(self, base_seconds: float, streak: int) -> float:
        if base_seconds <= 0.0:
            return 0.0
        exponent = min(max(0, int(streak) - 1), 4)
        return min(self.policy.max_backoff_seconds, base_seconds * (2**exponent))

    def _owner_of(
        self, candidate: Optional[str], state: TrackIdentityState, ts: float
    ) -> Optional[TrackIdentityState]:
        """Another recently seen track in the zone committed to ``candidate``."""

        cutoff = ts - self.policy.assignment_grace_seconds
        for other in self._states.values():
            if other is state or other.zone_id != state.zone_id:
                continue
            if other.identity_state != "staff" or other.staff_id != candidate:
                continue
            if other.last_seen_at is not None and other.last_seen_at >= cutoff:
                return other
        return None

    @staticmethod
    def _clear_pending(state: TrackIdentityState) -> None:
        state.pending_staff_id = None
        state.pending_timestamps = []
