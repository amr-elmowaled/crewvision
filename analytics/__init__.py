"""CrewVision Semester 1 Analytics Package (APP-03): 2D Scene Mapper + 6 Core KPIs."""

from analytics.models import (
    AnalyticsEvent,
    AnalyticsEventType,
    CameraGap,
    ConfiguredTable,
    CustomerCountSpan,
    MappedCustomer,
    MappedScene,
    MappedStaff,
    MappedTableSnapshot,
    ServiceVisit,
    StaffAttendanceRecord,
    StaffHourlyDistance,
    StaffStateEpisode,
    TableSession,
    get_staff_id,
    is_staff_person,
)
from analytics.pipeline import AnalyticsConfig, AnalyticsPipeline, PipelineTickResult
from analytics.scene_mapper import LightweightFloorProjector, SceneMapper
from analytics.service_detection import ServiceDetectionConfig, ServiceDetectionProcessor, ServiceLatencyStats
from analytics.staff_attendance import StaffAttendanceConfig, StaffAttendanceProcessor, ZoneInterval
from analytics.staff_movement import StaffMovementConfig, StaffMovementProcessor, StaffMovementSummary
from analytics.staff_table_assignment import StaffTableAssignmentProcessor, StaffTableSummary
from analytics.table_stay_duration import (
    StayDurationConfig,
    StayDurationSummary,
    TableOccupancyPhase,
    TableStayDurationProcessor,
)
from analytics.unique_customers import UniqueCustomerCountProcessor, ZoneCrowdednessSummary

__all__ = [
    "AnalyticsConfig",
    "AnalyticsEvent",
    "AnalyticsEventType",
    "AnalyticsPipeline",
    "CameraGap",
    "ConfiguredTable",
    "CustomerCountSpan",
    "LightweightFloorProjector",
    "MappedCustomer",
    "MappedScene",
    "MappedStaff",
    "MappedTableSnapshot",
    "PipelineTickResult",
    "SceneMapper",
    "ServiceDetectionConfig",
    "ServiceDetectionProcessor",
    "ServiceLatencyStats",
    "StaffAttendanceConfig",
    "StaffAttendanceProcessor",
    "StaffHourlyDistance",
    "StaffMovementConfig",
    "StaffMovementProcessor",
    "StaffMovementSummary",
    "StaffStateEpisode",
    "StaffTableAssignmentProcessor",
    "StaffTableSummary",
    "StayDurationConfig",
    "StayDurationSummary",
    "TableOccupancyPhase",
    "TableSession",
    "TableStayDurationProcessor",
    "UniqueCustomerCountProcessor",
    "ZoneCrowdednessSummary",
    "ZoneInterval",
    "get_staff_id",
    "is_staff_person",
]
