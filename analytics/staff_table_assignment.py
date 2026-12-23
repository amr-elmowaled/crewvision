"""KPI #6: Staff-to-Table Assignment & Distinct Tables Served (SRS FR-4.3, APP-03 #6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from analytics.models import ServiceVisit, normalize_id


@dataclass(frozen=True)
class StaffTableSummary:
    """Comparison of manager-assigned tables vs. actual distinct tables served by one waiter."""

    staff_id: str
    assigned_table_ids: tuple[str, ...]
    assigned_table_labels: tuple[str, ...]
    distinct_tables_served: tuple[str, ...]
    distinct_tables_served_count: int
    total_service_visits: int
    occupied_table_visits: int
    empty_table_visits: int
    assigned_visits_count: int
    cross_help_visits_count: int


class StaffTableAssignmentProcessor:
    """Tracks manager table assignments and real per-waiter table service coverage (KPI #6)."""

    def __init__(
        self,
        assignments: Mapping[str, Iterable[str | int]] | None = None,
        table_labels: Mapping[str | int, str] | None = None,
    ) -> None:
        self._assignments: dict[str, list[str]] = {}
        self._table_labels: dict[str, str] = {}
        if table_labels:
            for tid, lbl in table_labels.items():
                self._table_labels[normalize_id(tid, "table_id")] = str(lbl)
        if assignments:
            for sid, tids in assignments.items():
                self.assign_tables(sid, tids)

        # Track visits keyed by visit_id so both VISIT_STARTED and VISIT_ENDED update cleanly without double counting
        self._visits_by_id: dict[int, ServiceVisit] = {}
        self._last_staff_by_table: dict[str, tuple[str, float]] = {}

    def set_table_label(self, table_id: str | int, label: str) -> None:
        self._table_labels[normalize_id(table_id, "table_id")] = str(label)

    def assign_tables(self, staff_id: str, table_ids: Iterable[str | int]) -> None:
        """Assign a list of tables to a waiter (manager configuration)."""
        sid = normalize_id(staff_id, "staff_id")
        seen: list[str] = []
        for raw_tid in table_ids:
            tid = normalize_id(raw_tid, "table_id")
            if tid not in seen:
                seen.append(tid)
        self._assignments[sid] = seen

    def get_assigned_tables(self, staff_id: str) -> tuple[str, ...]:
        return tuple(self._assignments.get(staff_id, ()))

    def record_visits(self, visits: Iterable[ServiceVisit]) -> None:
        """Ingest newly started/ended ServiceVisit records from KPI #2."""
        for v in visits:
            self._visits_by_id[v.visit_id] = v
            if v.table_label:
                self._table_labels.setdefault(v.table_id, v.table_label)
            prev = self._last_staff_by_table.get(v.table_id)
            ts = v.ended_at if v.ended_at is not None else v.started_at
            if prev is None or ts >= prev[1]:
                self._last_staff_by_table[v.table_id] = (v.staff_id, ts)

    def get_last_serving_staff(self, table_id: str | int) -> tuple[str, float] | None:
        """Return (staff_id, timestamp) of the most recent waiter who served table_id."""
        return self._last_staff_by_table.get(normalize_id(table_id, "table_id"))

    def get_staff_summary(self, staff_id: str) -> StaffTableSummary:
        assigned = tuple(self._assignments.get(staff_id, ()))
        assigned_set = set(assigned)
        assigned_labels = tuple(self._table_labels.get(tid, f"Table {tid}") for tid in assigned)

        my_visits = [v for v in self._visits_by_id.values() if v.staff_id == staff_id]
        occ_visits = [v for v in my_visits if v.session_id is not None]
        empty_visits = [v for v in my_visits if v.session_id is None]

        # Distinct tables served prioritizes real customer-occupied visits (falls back to all if needed)
        served_tables = tuple(sorted({v.table_id for v in occ_visits}))
        assigned_visits = sum(1 for v in occ_visits if v.table_id in assigned_set)
        cross_help = sum(1 for v in occ_visits if assigned_set and v.table_id not in assigned_set)

        return StaffTableSummary(
            staff_id=staff_id,
            assigned_table_ids=assigned,
            assigned_table_labels=assigned_labels,
            distinct_tables_served=served_tables,
            distinct_tables_served_count=len(served_tables),
            total_service_visits=len(my_visits),
            occupied_table_visits=len(occ_visits),
            empty_table_visits=len(empty_visits),
            assigned_visits_count=assigned_visits,
            cross_help_visits_count=cross_help,
        )

    def get_all_staff_summaries(self) -> list[StaffTableSummary]:
        staff_ids = set(self._assignments.keys()) | {v.staff_id for v in self._visits_by_id.values()}
        return [self.get_staff_summary(sid) for sid in sorted(staff_ids)]

    def format_assigned_tables_label(self, staff_id: str) -> str:
        """Format assigned tables (or served tables if none assigned) for AnalyticsPage."""
        summary = self.get_staff_summary(staff_id)
        if summary.assigned_table_labels:
            return ", ".join(summary.assigned_table_labels)
        if summary.distinct_tables_served:
            return ", ".join(self._table_labels.get(t, f"Table {t}") for t in summary.distinct_tables_served)
        return "Unassigned"
