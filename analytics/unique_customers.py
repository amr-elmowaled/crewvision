"""KPI #3: Unique Customer Count & Zone Crowdedness / Utilization (SRS FR-3.1..3.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping

from analytics.models import (
    AnalyticsEvent,
    AnalyticsEventType,
    CustomerCountSpan,
    MappedScene,
    TableSession,
)


@dataclass(frozen=True)
class ZoneCrowdednessSummary:
    """Live & aggregated customer count and utilization for a zone."""

    zone_id: str
    zone_name: str
    customers_now: int
    seated_now: int
    unseated_now: int
    peak_customers: int
    mean_customers: float
    capacity: int
    utilization_pct: float


@dataclass
class _ZoneCountState:
    zone_id: str
    zone_name: str
    current_count: int = 0
    seated_now: int = 0
    unseated_now: int = 0
    span_started_at: float | None = None
    last_seen_at: float | None = None
    peak_customers: int = 0
    weighted_sum: float = 0.0
    monitored_sec: float = 0.0


class UniqueCustomerCountProcessor:
    """Deduplicated customer headcounts (seated sessions + unseated floor presence) & crowdedness (KPI #3)."""

    def __init__(
        self,
        zone_capacities: Mapping[str, int] | None = None,
        default_capacity: int = 40,
        bin_minutes: int = 15,
    ) -> None:
        self._capacities: dict[str, int] = {str(k): max(1, int(v)) for k, v in (zone_capacities or {}).items()}
        self.default_capacity = max(1, int(default_capacity))
        self.bin_sec = max(60.0, float(bin_minutes) * 60.0)
        self._zones: dict[str, _ZoneCountState] = {}
        self._closed_spans: list[CustomerCountSpan] = []
        # Track bin peaks/means: (zone_id, bin_start) -> [weighted_sum, total_sec, peak]
        self._bins: dict[tuple[str, float], list[float]] = {}

    def set_zone_capacity(self, zone_id: str, capacity: int) -> None:
        self._capacities[str(zone_id)] = max(1, int(capacity))

    def process_scene(
        self,
        scene: MappedScene,
        active_sessions: Iterable[TableSession] = (),
    ) -> list[AnalyticsEvent]:
        """Update live zone headcounts and emit CustomerCountEvent on meaningful changes."""
        ts = float(scene.timestamp)
        zid = scene.zone_id
        zstate = self._zones.get(zid)
        if zstate is None:
            zstate = _ZoneCountState(zone_id=zid, zone_name=scene.zone_name)
            self._zones[zid] = zstate

        if zstate.last_seen_at is not None and ts < zstate.last_seen_at:
            return []

        zstate.zone_name = scene.zone_name

        # Identify which customer track IDs are currently seated at tables in this zone
        seated_track_ids: set[int] = set()
        for tbl in scene.tables:
            seated_track_ids.update(tbl.occupant_track_ids)

        zone_sessions = [s for s in active_sessions if s.zone_id == zid and s.is_open]
        seated_confirmed = sum(s.party_size for s in zone_sessions)
        # If no confirmed session yet (e.g. first <10s), fall back to raw seated track count
        seated_now = max(seated_confirmed, len(seated_track_ids))
        unseated_now = sum(1 for c in scene.customers if c.track_id not in seated_track_ids)
        total_now = seated_now + unseated_now

        events: list[AnalyticsEvent] = []

        if zstate.last_seen_at is None:
            zstate.current_count = total_now
            zstate.seated_now = seated_now
            zstate.unseated_now = unseated_now
            zstate.span_started_at = ts
            zstate.last_seen_at = ts
            zstate.peak_customers = max(zstate.peak_customers, total_now)
            events.append(
                AnalyticsEvent(
                    event_type=AnalyticsEventType.CUSTOMER_COUNT_CHANGED,
                    timestamp=ts,
                    zone_id=zid,
                    payload=CustomerCountSpan(
                        zone_id=zid,
                        customer_count=total_now,
                        started_at=ts,
                        last_seen_at=ts,
                        is_closed=False,
                    ).to_dict(),
                )
            )
            return events

        dt = max(0.0, ts - zstate.last_seen_at)
        # Ignore huge camera outage jumps (> 5 s) when integrating time-weighted averages
        if 0.0 < dt <= 5.0:
            zstate.weighted_sum += zstate.current_count * dt
            zstate.monitored_sec += dt
            b_start = math.floor(ts / self.bin_sec) * self.bin_sec
            b = self._bins.setdefault((zid, b_start), [0.0, 0.0, 0.0])
            b[0] += zstate.current_count * dt
            b[1] += dt
            b[2] = max(b[2], float(total_now))

        zstate.seated_now = seated_now
        zstate.unseated_now = unseated_now
        zstate.peak_customers = max(zstate.peak_customers, total_now)

        if total_now != zstate.current_count:
            if zstate.span_started_at is not None:
                closed = CustomerCountSpan(
                    zone_id=zid,
                    customer_count=zstate.current_count,
                    started_at=zstate.span_started_at,
                    last_seen_at=zstate.last_seen_at,
                    is_closed=True,
                )
                self._closed_spans.append(closed)
            zstate.current_count = total_now
            zstate.span_started_at = ts
            events.append(
                AnalyticsEvent(
                    event_type=AnalyticsEventType.CUSTOMER_COUNT_CHANGED,
                    timestamp=ts,
                    zone_id=zid,
                    payload=CustomerCountSpan(
                        zone_id=zid,
                        customer_count=total_now,
                        started_at=ts,
                        last_seen_at=ts,
                        is_closed=False,
                    ).to_dict(),
                )
            )

        zstate.last_seen_at = ts
        return events

    def get_unique_customer_visits(
        self,
        completed_sessions: Iterable[TableSession],
        active_sessions: Iterable[TableSession] = (),
        include_active: bool = True,
    ) -> int:
        """Deduplicated total customer visits derived from confirmed table party sizes (immune to track flicker)."""
        total = sum(s.party_size for s in completed_sessions)
        if include_active:
            total += sum(s.party_size for s in active_sessions if s.is_open)
        return total

    def get_customers_now(self, zone_id: str | None = None) -> int:
        if zone_id is not None:
            z = self._zones.get(str(zone_id))
            return z.current_count if z else 0
        return sum(z.current_count for z in self._zones.values())

    def get_zone_summary(self, zone_id: str) -> ZoneCrowdednessSummary | None:
        z = self._zones.get(str(zone_id))
        if z is None:
            return None
        cap = self._capacities.get(z.zone_id, self.default_capacity)
        mean_c = (z.weighted_sum / z.monitored_sec) if z.monitored_sec > 0.0 else float(z.current_count)
        util_pct = min(100.0, (z.current_count / cap) * 100.0)
        return ZoneCrowdednessSummary(
            zone_id=z.zone_id,
            zone_name=z.zone_name,
            customers_now=z.current_count,
            seated_now=z.seated_now,
            unseated_now=z.unseated_now,
            peak_customers=z.peak_customers,
            mean_customers=round(mean_c, 2),
            capacity=cap,
            utilization_pct=round(util_pct, 1),
        )

    def get_time_bins(self, zone_id: str | None = None) -> list[dict[str, float | str]]:
        """Return chronological crowdedness bins (mean & peak) for Analytics/Overview curves."""
        agg: dict[float, list[float]] = {}
        for (zid, b_start), (wsum, sec, peak) in self._bins.items():
            if zone_id is not None and zid != str(zone_id):
                continue
            cur = agg.setdefault(b_start, [0.0, 0.0, 0.0])
            cur[0] += wsum
            cur[1] += sec
            cur[2] += peak
        out: list[dict[str, float | str]] = []
        for b_start in sorted(agg.keys()):
            wsum, sec, peak = agg[b_start]
            out.append(
                {
                    "bin_start": b_start,
                    "mean_customers": round(wsum / sec, 2) if sec > 0 else 0.0,
                    "peak_customers": round(peak, 2),
                }
            )
        return out
