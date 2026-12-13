"""M5 — dashboard Streamlit et fonctions de présentation."""

from smart_parking.dashboard.presentation import (
    ParkingSummary,
    alerts_to_dataframe,
    annotate_parking,
    latest_results_by_space,
    metrics_to_dataframe,
    results_to_dataframe,
    series_to_dataframe,
    statistics_to_dataframe,
    status_color,
    status_label,
    summarize_results,
)
from smart_parking.dashboard.sources import (
    DataSourceError,
    LiveIntegrationUnavailable,
    ParkingSnapshot,
    SnapshotProvider,
    SpaceConfig,
    build_snapshot,
    load_demo_snapshot,
    load_spaces_config,
    parse_space_config,
)
from smart_parking.dashboard.views import run_dashboard

__all__ = [
    "DataSourceError",
    "LiveIntegrationUnavailable",
    "ParkingSnapshot",
    "ParkingSummary",
    "SnapshotProvider",
    "SpaceConfig",
    "alerts_to_dataframe",
    "annotate_parking",
    "build_snapshot",
    "latest_results_by_space",
    "load_demo_snapshot",
    "load_spaces_config",
    "metrics_to_dataframe",
    "parse_space_config",
    "results_to_dataframe",
    "run_dashboard",
    "series_to_dataframe",
    "statistics_to_dataframe",
    "status_color",
    "status_label",
    "summarize_results",
]
