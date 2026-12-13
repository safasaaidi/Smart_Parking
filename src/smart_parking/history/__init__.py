"""M6 — historique SQLite et statistiques temporelles."""

from smart_parking.history.repository import (
    HistoryError,
    HistoryRepository,
    HistoryStorageError,
    HistoryValidationError,
)
from smart_parking.history.statistics import (
    OccupancyBucket,
    OccupancyTrend,
    ParkingStatistics,
    SpaceOccupancySummary,
    StatisticsError,
    compute_occupancy_series,
    compute_parking_statistics,
    compute_trend,
    summarize_space,
)

__all__ = [
    "HistoryError",
    "HistoryRepository",
    "HistoryStorageError",
    "HistoryValidationError",
    "OccupancyBucket",
    "OccupancyTrend",
    "ParkingStatistics",
    "SpaceOccupancySummary",
    "StatisticsError",
    "compute_occupancy_series",
    "compute_parking_statistics",
    "compute_trend",
    "summarize_space",
]
