"""Structured data models and sample dataset provider for CrewVision App UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TableStatus(str, Enum):
    """Display state for each restaurant table on the floor map."""

    OCCUPIED = "occupied"
    AVAILABLE = "available"
    NEEDS_ATTENTION = "needs_attention"


@dataclass(frozen=True)
class TableState:
    """Snapshot state for a configured restaurant table."""

    table_id: int
    label: str
    seats: int
    guests: int
    status: TableStatus
    occupied_minutes: int
    last_service_minutes_ago: int | None
    last_staff_name: str | None
    row: int
    col: int
    occupied_since_label: str | None = None


@dataclass(frozen=True)
class StaffFloorMarker:
    """Projected 2D floor position for an active staff member."""

    staff_id: str
    name: str
    initials: str
    role: str
    norm_x: float
    norm_y: float


@dataclass(frozen=True)
class AlertItem:
    """Actionable item displayed in the Overview Needs Attention list."""

    severity: str  # "warning" | "critical"
    title: str
    description: str
    target_type: str  # "table" | "camera"
    target_id: int


@dataclass(frozen=True)
class TimeSeriesPoint:
    """Single x/y point for line or bar charts."""

    label: str
    value: float


@dataclass
class OverviewSnapshot:
    """Complete view state consumed by OverviewPage."""

    branch_name: str
    period: str
    is_live: bool
    customers_now: int
    staff_on_floor: int
    tables: list[TableState]
    staff_markers: list[StaffFloorMarker]
    alerts: list[AlertItem]
    customer_activity: list[TimeSeriesPoint]
    cameras_online: int
    cameras_offline: int
    active_camera_label: str
    selected_table_id: int = 7

    @property
    def total_tables(self) -> int:
        return len(self.tables)

    @property
    def occupied_tables(self) -> int:
        return sum(1 for t in self.tables if t.status != TableStatus.AVAILABLE)

    @property
    def awaiting_service_count(self) -> int:
        return sum(1 for t in self.tables if t.status == TableStatus.NEEDS_ATTENTION)


@dataclass(frozen=True)
class TableActivityEvent:
    """Single observed event entry in a table's activity timeline."""

    time_label: str
    description: str


@dataclass
class TablesSnapshot:
    """Complete view state consumed by TablesPage."""

    branch_name: str
    is_live: bool
    current_time_label: str
    tables: list[TableState]
    selected_table_id: int
    activity_log: dict[int, list[TableActivityEvent]] = field(default_factory=dict)
    occupancy_today: list[TimeSeriesPoint] = field(default_factory=list)

    @property
    def total_tables(self) -> int:
        return len(self.tables)

    @property
    def occupied_count(self) -> int:
        return sum(1 for t in self.tables if t.status != TableStatus.AVAILABLE)

    @property
    def available_count(self) -> int:
        return sum(1 for t in self.tables if t.status == TableStatus.AVAILABLE)

    @property
    def needs_attention_count(self) -> int:
        return sum(1 for t in self.tables if t.status == TableStatus.NEEDS_ATTENTION)


@dataclass(frozen=True)
class HeatmapPoint:
    """Relative normalized floor coordinate with density intensity."""

    norm_x: float
    norm_y: float
    intensity: float


@dataclass(frozen=True)
class StaffActivityRow:
    """Per-staff KPI summary aligning with Semester 1 KPIs."""

    staff_id: str
    name: str
    service_visits: int
    active_minutes: int
    idle_minutes: int
    assigned_tables: str
    attendance_status: str = "On shift"
    shift_hours: float = 6.5
    distance_meters: int = 0

    @property
    def active_pct(self) -> int:
        """Percentage of observed shift time spent actively working."""
        total = self.active_minutes + self.idle_minutes
        return int(round((self.active_minutes / total) * 100.0)) if total > 0 else 0


@dataclass(frozen=True)
class TableAnalyticsRow:
    """Per-table KPI breakdown for Analytics sub-views."""

    table_id: int
    label: str
    occupancy_pct: int
    avg_stay_min: int
    turns_count: int


@dataclass
class AnalyticsSnapshot:
    """Complete view state consumed by AnalyticsPage."""

    branch_name: str
    date_range: str
    updated_label: str
    customer_visits: int
    customer_visits_delta: str
    avg_occupancy_pct: int
    avg_occupancy_delta: str
    avg_table_time_min: int
    avg_table_time_delta: str
    service_visits: int
    service_visits_delta: str
    hourly_visits: list[TimeSeriesPoint]
    occupancy_by_day: list[TimeSeriesPoint]
    heatmap_points: list[HeatmapPoint] = field(default_factory=list)
    staff_activity: list[StaffActivityRow] = field(default_factory=list)
    table_breakdown: list[TableAnalyticsRow] = field(default_factory=list)
    peak_activity_summary: str = ""
    most_occupied_summary: str = ""
    period_caption: str = "selected week"
    comparison_label: str = "vs previous week"


@dataclass(frozen=True)
class ZonePresenceSegment:
    """Single continuous observed-presence interval in a zone (24h float hours)."""

    zone: str
    start_hour: float
    end_hour: float


@dataclass(frozen=True)
class StaffMemberDetail:
    """Detailed status and timeline intervals for one staff member on StaffPage."""

    staff_id: str
    name: str
    initials: str
    role: str
    current_zone: str
    service_visits: int | None
    on_floor: bool
    first_observed: str
    tables_visited: int
    avatar_color: str
    timeline_segments: list[ZonePresenceSegment] = field(default_factory=list)
    status_label: str | None = None


@dataclass
class StaffSnapshot:
    """Complete view state consumed by StaffPage."""

    branch_name: str
    period: str
    registered_staff: int
    on_floor_now: int
    service_visits_today: int
    assigned_zones: int
    members: list[StaffMemberDetail] = field(default_factory=list)
    zones_order: list[str] = field(default_factory=lambda: ["Main Hall", "Service Counter", "Terrace"])
    selected_staff_id: str = "ST-001"


class SampleDataProvider:
    """Provides mockup-aligned sample snapshots prior to live VisionEngine/PostgreSQL hookup."""

    @staticmethod
    def get_overview(period: str = "Today") -> OverviewSnapshot:
        tables = [
            TableState(1, "01", 4, 4, TableStatus.OCCUPIED, 46, 3, "Ahmed Hassan", 0, 0),
            TableState(2, "02", 4, 0, TableStatus.AVAILABLE, 0, None, None, 0, 1),
            TableState(3, "03", 4, 2, TableStatus.OCCUPIED, 32, 4, "Sara Mostafa", 0, 2),
            TableState(4, "04", 2, 0, TableStatus.AVAILABLE, 0, None, None, 0, 3),
            TableState(5, "05", 4, 3, TableStatus.OCCUPIED, 41, 2, "Omar Ali", 0, 4),
            TableState(6, "06", 4, 0, TableStatus.AVAILABLE, 0, None, None, 0, 5),
            TableState(7, "07", 4, 4, TableStatus.NEEDS_ATTENTION, 24, 8, "Ahmed Hassan", 1, 0),
            TableState(8, "08", 4, 2, TableStatus.OCCUPIED, 19, 3, "Sara Mostafa", 1, 1),
            TableState(9, "09", 4, 0, TableStatus.AVAILABLE, 0, None, None, 1, 2),
            TableState(10, "10", 4, 4, TableStatus.OCCUPIED, 35, 1, "Karim Adel", 1, 3),
            TableState(11, "11", 2, 0, TableStatus.AVAILABLE, 0, None, None, 1, 4),
            TableState(12, "12", 4, 4, TableStatus.NEEDS_ATTENTION, 57, 6, "Omar Ali", 1, 5),
            TableState(13, "13", 4, 0, TableStatus.AVAILABLE, 0, None, None, 2, 0),
            TableState(14, "14", 4, 3, TableStatus.OCCUPIED, 28, 4, "Karim Adel", 2, 1),
            TableState(15, "15", 4, 4, TableStatus.OCCUPIED, 22, 5, "Ahmed Hassan", 2, 2),
            TableState(16, "16", 4, 3, TableStatus.OCCUPIED, 39, 2, "Sara Mostafa", 2, 3),
            TableState(17, "17", 4, 2, TableStatus.OCCUPIED, 14, 3, "Omar Ali", 2, 4),
            TableState(18, "18", 4, 3, TableStatus.OCCUPIED, 31, 4, "Karim Adel", 2, 5),
        ]

        if period == "Yesterday":
            customers_now = 31
            activity_values = [5, 8, 16, 25, 28, 22, 20, 24, 29, 39, 37, 34, 28]
            alerts = [
                AlertItem("warning", "Table 05", "No service visit for 7 min", "table", 5),
                AlertItem("warning", "Table 14", "No service visit for 5 min", "table", 14),
            ]
        elif period == "This Shift":
            customers_now = 42
            activity_values = [8, 12, 21, 30, 34, 27, 25, 31, 36, 45, 43, 40, 35]
            alerts = [
                AlertItem("warning", "Table 07", "No service visit for 8 min", "table", 7),
                AlertItem("warning", "Table 12", "No service visit for 6 min", "table", 12),
                AlertItem("critical", "Camera 03", "Connection lost", "camera", 3),
            ]
        else:
            customers_now = 38
            activity_values = [6, 10, 18, 27, 30, 24, 22, 26, 32, 42, 40, 38, 33]
            alerts = [
                AlertItem("warning", "Table 07", "No service visit for 8 min", "table", 7),
                AlertItem("warning", "Table 12", "No service visit for 6 min", "table", 12),
                AlertItem("critical", "Camera 03", "Connection lost", "camera", 3),
            ]

        hours = [
            "10 AM", "11 AM", "12 PM", "1 PM", "2 PM", "3 PM",
            "4 PM", "5 PM", "6 PM", "7 PM", "8 PM", "9 PM", "10 PM",
        ]
        customer_activity = [
            TimeSeriesPoint(lbl, float(val)) for lbl, val in zip(hours, activity_values)
        ]

        staff_markers = [
            StaffFloorMarker("ST-001", "Ahmed Hassan", "AM", "Waiter", 0.21, 0.34),
            StaffFloorMarker("ST-002", "Jana Samir", "JS", "Waiter", 0.56, 0.34),
            StaffFloorMarker("ST-003", "Mostafa Tarek", "MT", "Waiter", 0.32, 0.56),
            StaffFloorMarker("ST-004", "Eman Lotfy", "EL", "Waiter", 0.56, 0.56),
            StaffFloorMarker("ST-005", "Ramy Diab", "RD", "Host", 0.50, 0.78),
            StaffFloorMarker("ST-006", "Karim Adel", "KP", "Waiter", 0.83, 0.78),
        ]

        return OverviewSnapshot(
            branch_name="Downtown Branch",
            period=period,
            is_live=True,
            customers_now=customers_now,
            staff_on_floor=len(staff_markers),
            tables=tables,
            staff_markers=staff_markers,
            alerts=alerts,
            customer_activity=customer_activity,
            cameras_online=3,
            cameras_offline=1,
            active_camera_label="Camera 01",
            selected_table_id=7,
        )

    @staticmethod
    def get_tables() -> TablesSnapshot:
        tables = [
            TableState(1, "01", 4, 4, TableStatus.OCCUPIED, 46, 3, "Ahmed Hassan", 0, 0, "1:14 PM"),
            TableState(2, "02", 4, 0, TableStatus.AVAILABLE, 0, None, None, 0, 1),
            TableState(3, "03", 4, 2, TableStatus.OCCUPIED, 32, 4, "Sara Mostafa", 0, 2, "1:28 PM"),
            TableState(4, "04", 2, 0, TableStatus.AVAILABLE, 0, None, None, 0, 3),
            TableState(5, "05", 4, 3, TableStatus.OCCUPIED, 41, 2, "Omar Ali", 0, 4, "1:19 PM"),
            TableState(6, "06", 4, 0, TableStatus.AVAILABLE, 0, None, None, 0, 5),
            TableState(7, "07", 4, 4, TableStatus.NEEDS_ATTENTION, 24, 8, "Ahmed Hassan", 1, 0, "1:36 PM"),
            TableState(8, "08", 4, 2, TableStatus.OCCUPIED, 19, 3, "Sara Mostafa", 1, 1, "1:41 PM"),
            TableState(9, "09", 4, 0, TableStatus.AVAILABLE, 0, None, None, 1, 2),
            TableState(10, "10", 4, 0, TableStatus.AVAILABLE, 0, None, None, 1, 3),
            TableState(11, "11", 2, 0, TableStatus.AVAILABLE, 0, None, None, 1, 4),
            TableState(12, "12", 4, 4, TableStatus.NEEDS_ATTENTION, 57, 6, "Omar Ali", 1, 5, "1:03 PM"),
            TableState(13, "13", 4, 0, TableStatus.AVAILABLE, 0, None, None, 2, 0),
            TableState(14, "14", 4, 3, TableStatus.OCCUPIED, 28, 4, "Karim Adel", 2, 1, "1:32 PM"),
            TableState(15, "15", 4, 4, TableStatus.OCCUPIED, 22, 5, "Ahmed Hassan", 2, 2, "1:38 PM"),
            TableState(16, "16", 4, 3, TableStatus.OCCUPIED, 39, 2, "Sara Mostafa", 2, 3, "1:21 PM"),
            TableState(17, "17", 4, 0, TableStatus.AVAILABLE, 0, None, None, 2, 4),
            TableState(18, "18", 4, 3, TableStatus.OCCUPIED, 31, 4, "Karim Adel", 2, 5, "1:29 PM"),
        ]

        activity_log = {
            7: [
                TableActivityEvent("1:36 PM", "Guests seated"),
                TableActivityEvent("1:40 PM", "Staff visit observed"),
                TableActivityEvent("1:52 PM", "Staff visit observed"),
            ],
            12: [
                TableActivityEvent("1:03 PM", "Guests seated"),
                TableActivityEvent("1:11 PM", "Staff visit observed"),
                TableActivityEvent("1:54 PM", "Staff visit observed"),
            ],
            1: [
                TableActivityEvent("1:14 PM", "Guests seated"),
                TableActivityEvent("1:25 PM", "Staff visit observed"),
                TableActivityEvent("1:57 PM", "Staff visit observed"),
            ],
        }

        hours = ["10 AM", "11 AM", "12 PM", "1 PM", "2 PM"]
        occupancy_values = [6.0, 8.0, 9.0, 9.0, 10.0]
        occupancy_today = [
            TimeSeriesPoint(lbl, val) for lbl, val in zip(hours, occupancy_values)
        ]

        return TablesSnapshot(
            branch_name="Downtown Branch",
            is_live=True,
            current_time_label="2:00 PM",
            tables=tables,
            selected_table_id=7,
            activity_log=activity_log,
            occupancy_today=occupancy_today,
        )

    @staticmethod
    def get_analytics(date_range: str = "Nov 21 – Nov 27, 2026") -> AnalyticsSnapshot:
        today_preset = {
            "period_caption": "today",
            "comparison_label": "vs yesterday",
            "visits": 194,
            "visits_delta": "+6.8%",
            "occ": 71,
            "occ_delta": "+3.1 pts",
            "time": 44,
            "time_delta": "-2 min",
            "service": 142,
            "service_delta": "+4.9%",
            "hourly": [14, 24, 35, 29, 46, 62, 40],
            "daily": [54, 58, 61, 66, 75, 84, 71],
            "staff_rows": [
                StaffActivityRow("ST-001", "Ahmed", 44, 342, 48, "Table 01, 07, 15", "Present · 10:02 AM", 6.5, 2940),
                StaffActivityRow("ST-002", "Omar", 38, 318, 62, "Table 05, 12, 17", "Present · 10:05 AM", 6.3, 2610),
                StaffActivityRow("ST-003", "Sara", 33, 295, 55, "Table 03, 08, 16", "Present · 10:08 AM", 5.8, 2380),
                StaffActivityRow("ST-004", "Karim", 27, 270, 74, "Table 10, 14, 18", "Present · 10:15 AM", 5.7, 2090),
            ],
            "table_rows": [
                TableAnalyticsRow(7, "Table 07", 89, 46, 8),
                TableAnalyticsRow(8, "Table 08", 84, 49, 7),
                TableAnalyticsRow(12, "Table 12", 81, 52, 6),
                TableAnalyticsRow(1, "Table 01", 76, 43, 6),
                TableAnalyticsRow(3, "Table 03", 70, 41, 5),
                TableAnalyticsRow(16, "Table 16", 66, 39, 5),
            ],
            "heatmap": [
                HeatmapPoint(0.22, 0.50, 0.58),
                HeatmapPoint(0.36, 0.46, 0.86),
                HeatmapPoint(0.50, 0.50, 0.92),
                HeatmapPoint(0.66, 0.52, 0.72),
                HeatmapPoint(0.84, 0.50, 0.88),
                HeatmapPoint(0.86, 0.36, 0.52),
                HeatmapPoint(0.86, 0.64, 0.48),
                HeatmapPoint(0.14, 0.50, 0.40),
            ],
            "peak": "Peak activity: Today, 7–8 PM",
            "most": "Most occupied: Table 07 · 89%",
        }

        presets = {
            "Nov 21 – Nov 27, 2026": {
                "period_caption": "selected week",
                "comparison_label": "vs previous week",
                "visits": 1248,
                "visits_delta": "+12.4%",
                "occ": 68,
                "occ_delta": "+5.2 pts",
                "time": 47,
                "time_delta": "-3 min",
                "service": 864,
                "service_delta": "+8.1%",
                "hourly": [36, 82, 122, 102, 186, 260, 145],
                "daily": [52, 56, 60, 63, 72, 86, 71],
                "staff_rows": [
                    StaffActivityRow("ST-001", "Ahmed", 276, 2140, 260, "Table 01, 07, 15", "6/6 shifts", 40.0, 18420),
                    StaffActivityRow("ST-002", "Omar", 222, 1980, 360, "Table 05, 12, 17", "6/6 shifts", 39.0, 16210),
                    StaffActivityRow("ST-003", "Sara", 198, 1860, 300, "Table 03, 08, 16", "5/6 shifts", 36.0, 14950),
                    StaffActivityRow("ST-004", "Karim", 168, 1710, 450, "Table 10, 14, 18", "5/6 shifts", 36.0, 13480),
                ],
                "table_rows": [
                    TableAnalyticsRow(8, "Table 08", 86, 51, 42),
                    TableAnalyticsRow(7, "Table 07", 82, 48, 39),
                    TableAnalyticsRow(12, "Table 12", 79, 54, 35),
                    TableAnalyticsRow(1, "Table 01", 74, 46, 34),
                    TableAnalyticsRow(3, "Table 03", 69, 43, 31),
                    TableAnalyticsRow(16, "Table 16", 65, 41, 29),
                ],
                "heatmap": [
                    HeatmapPoint(0.24, 0.50, 0.52),
                    HeatmapPoint(0.37, 0.50, 0.72),
                    HeatmapPoint(0.52, 0.50, 1.00),
                    HeatmapPoint(0.67, 0.50, 0.76),
                    HeatmapPoint(0.84, 0.50, 0.96),
                    HeatmapPoint(0.87, 0.36, 0.56),
                    HeatmapPoint(0.87, 0.64, 0.54),
                    HeatmapPoint(0.14, 0.50, 0.34),
                ],
                "peak": "Peak activity: Friday, 7–9 PM",
                "most": "Most occupied: Table 08 · 86%",
            },
            "Today (Dec 7, 2026)": today_preset,
            "Today (Dec 6, 2026)": today_preset,
            "Last 30 Days": {
                "period_caption": "last 30 days",
                "comparison_label": "vs previous 30 days",
                "visits": 5120,
                "visits_delta": "+15.2%",
                "occ": 66,
                "occ_delta": "+4.0 pts",
                "time": 49,
                "time_delta": "-1 min",
                "service": 3480,
                "service_delta": "+9.4%",
                "hourly": [140, 310, 465, 390, 720, 990, 560],
                "daily": [50, 55, 59, 64, 74, 88, 72],
                "staff_rows": [
                    StaffActivityRow("ST-001", "Ahmed", 1080, 9120, 1080, "Table 01, 07, 15", "25/26 shifts", 170.0, 76400),
                    StaffActivityRow("ST-002", "Omar", 910, 8460, 1500, "Table 05, 12, 17", "24/26 shifts", 166.0, 68200),
                    StaffActivityRow("ST-003", "Sara", 815, 7920, 1320, "Table 03, 08, 16", "23/26 shifts", 154.0, 62100),
                    StaffActivityRow("ST-004", "Karim", 675, 7380, 1860, "Table 10, 14, 18", "23/26 shifts", 154.0, 55900),
                ],
                "table_rows": [
                    TableAnalyticsRow(8, "Table 08", 84, 52, 176),
                    TableAnalyticsRow(7, "Table 07", 80, 49, 168),
                    TableAnalyticsRow(12, "Table 12", 77, 55, 154),
                    TableAnalyticsRow(1, "Table 01", 73, 47, 148),
                    TableAnalyticsRow(3, "Table 03", 68, 44, 136),
                    TableAnalyticsRow(16, "Table 16", 64, 42, 129),
                ],
                "heatmap": [
                    HeatmapPoint(0.25, 0.50, 0.56),
                    HeatmapPoint(0.39, 0.50, 0.78),
                    HeatmapPoint(0.54, 0.50, 0.98),
                    HeatmapPoint(0.69, 0.50, 0.82),
                    HeatmapPoint(0.85, 0.50, 1.00),
                    HeatmapPoint(0.87, 0.35, 0.62),
                    HeatmapPoint(0.87, 0.65, 0.60),
                    HeatmapPoint(0.15, 0.50, 0.38),
                ],
                "peak": "Peak activity: Saturdays, 7–9 PM",
                "most": "Most occupied: Table 08 · 84%",
            },
        }
        cfg = presets.get(date_range, presets["Nov 21 – Nov 27, 2026"])

        hour_labels = ["10 AM", "12 PM", "2 PM", "4 PM", "6 PM", "8 PM", "10 PM"]
        day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

        return AnalyticsSnapshot(
            branch_name="Downtown Branch",
            date_range=date_range,
            updated_label="Sample data · Updated 2 min ago",
            customer_visits=cfg["visits"],
            customer_visits_delta=cfg["visits_delta"],
            avg_occupancy_pct=cfg["occ"],
            avg_occupancy_delta=cfg["occ_delta"],
            avg_table_time_min=cfg["time"],
            avg_table_time_delta=cfg["time_delta"],
            service_visits=cfg["service"],
            service_visits_delta=cfg["service_delta"],
            hourly_visits=[TimeSeriesPoint(l, float(v)) for l, v in zip(hour_labels, cfg["hourly"])],
            occupancy_by_day=[TimeSeriesPoint(l, float(v)) for l, v in zip(day_labels, cfg["daily"])],
            heatmap_points=list(cfg["heatmap"]),
            staff_activity=list(cfg["staff_rows"]),
            table_breakdown=list(cfg["table_rows"]),
            peak_activity_summary=cfg["peak"],
            most_occupied_summary=cfg["most"],
            period_caption=cfg["period_caption"],
            comparison_label=cfg["comparison_label"],
        )

    @staticmethod
    def get_staff(period: str = "Today") -> StaffSnapshot:
        scale = 1.0 if period == "Today" else (0.85 if period == "Yesterday" else 0.55)
        members = [
            StaffMemberDetail(
                staff_id="ST-001",
                name="Ahmed Hassan",
                initials="AH",
                role="Waiter",
                current_zone="Main Hall",
                service_visits=max(1, int(round(32 * scale))),
                on_floor=True,
                first_observed="10:02 AM",
                tables_visited=max(1, int(round(18 * scale))),
                avatar_color="#0F9D8A",
                timeline_segments=[
                    ZonePresenceSegment("Main Hall", 10.0, 11.75),
                    ZonePresenceSegment("Service Counter", 10.55, 11.25),
                    ZonePresenceSegment("Terrace", 11.35, 12.35),
                    ZonePresenceSegment("Main Hall", 12.75, 14.30),
                    ZonePresenceSegment("Terrace", 13.50, 15.25),
                    ZonePresenceSegment("Main Hall", 14.75, 16.0),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-002",
                name="Omar Ali",
                initials="OA",
                role="Waiter",
                current_zone="Terrace",
                service_visits=max(1, int(round(28 * scale))),
                on_floor=True,
                first_observed="10:08 AM",
                tables_visited=max(1, int(round(15 * scale))),
                avatar_color="#2563EB",
                timeline_segments=[
                    ZonePresenceSegment("Terrace", 10.15, 12.40),
                    ZonePresenceSegment("Service Counter", 11.80, 12.20),
                    ZonePresenceSegment("Main Hall", 12.50, 13.45),
                    ZonePresenceSegment("Terrace", 13.60, 15.85),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-003",
                name="Sara Mostafa",
                initials="SM",
                role="Waiter",
                current_zone="Main Hall",
                service_visits=max(1, int(round(26 * scale))),
                on_floor=True,
                first_observed="10:15 AM",
                tables_visited=max(1, int(round(14 * scale))),
                avatar_color="#0F766E",
                timeline_segments=[
                    ZonePresenceSegment("Main Hall", 10.25, 13.10),
                    ZonePresenceSegment("Service Counter", 12.60, 13.30),
                    ZonePresenceSegment("Main Hall", 13.50, 16.0),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-004",
                name="Karim Adel",
                initials="KA",
                role="Waiter",
                current_zone="Terrace",
                service_visits=max(1, int(round(24 * scale))),
                on_floor=True,
                first_observed="10:20 AM",
                tables_visited=max(1, int(round(13 * scale))),
                avatar_color="#D97706",
                timeline_segments=[
                    ZonePresenceSegment("Terrace", 10.35, 12.80),
                    ZonePresenceSegment("Service Counter", 12.90, 13.35),
                    ZonePresenceSegment("Terrace", 13.45, 15.70),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-005",
                name="Nour Ahmed",
                initials="NA",
                role="Host",
                current_zone="Entrance",
                service_visits=None,
                on_floor=True,
                first_observed="09:55 AM",
                tables_visited=0,
                avatar_color="#7C3AED",
                timeline_segments=[
                    ZonePresenceSegment("Main Hall", 10.0, 11.20),
                    ZonePresenceSegment("Service Counter", 12.10, 12.55),
                    ZonePresenceSegment("Main Hall", 13.20, 15.60),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-006",
                name="Youssef Samir",
                initials="YS",
                role="Supervisor",
                current_zone="Main Hall",
                service_visits=None,
                on_floor=True,
                first_observed="10:00 AM",
                tables_visited=0,
                avatar_color="#475569",
                timeline_segments=[
                    ZonePresenceSegment("Main Hall", 10.0, 12.0),
                    ZonePresenceSegment("Service Counter", 12.0, 12.60),
                    ZonePresenceSegment("Terrace", 12.70, 14.10),
                    ZonePresenceSegment("Main Hall", 14.20, 16.0),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-007",
                name="Jana Samir",
                initials="JS",
                role="Waiter",
                current_zone="Off Floor",
                service_visits=max(1, int(round(18 * scale))),
                on_floor=False,
                first_observed="10:05 AM",
                tables_visited=max(1, int(round(10 * scale))),
                avatar_color="#0284C7",
                timeline_segments=[
                    ZonePresenceSegment("Main Hall", 10.10, 12.30),
                    ZonePresenceSegment("Service Counter", 11.50, 11.95),
                ],
            ),
            StaffMemberDetail(
                staff_id="ST-008",
                name="Ramy Diab",
                initials="RD",
                role="Waiter",
                current_zone="Off Floor",
                service_visits=max(1, int(round(14 * scale))),
                on_floor=False,
                first_observed="10:30 AM",
                tables_visited=max(1, int(round(8 * scale))),
                avatar_color="#059669",
                timeline_segments=[
                    ZonePresenceSegment("Terrace", 10.50, 13.15),
                ],
            ),
        ]
        on_floor = sum(1 for m in members if m.on_floor)
        total_visits = sum(m.service_visits or 0 for m in members)
        return StaffSnapshot(
            branch_name="Downtown Branch",
            period=period,
            registered_staff=len(members),
            on_floor_now=on_floor,
            service_visits_today=total_visits,
            assigned_zones=3,
            members=members,
            zones_order=["Main Hall", "Service Counter", "Terrace"],
            selected_staff_id="ST-001",
        )
