"""M4 — détection d'occupation."""

from smart_parking.detection.config import DetectorConfig, DetectorConfigError
from smart_parking.detection.occupancy_detector import (
    DetectionInputError,
    MaskTooSmallError,
    detect_all_spaces,
    detect_space_occupancy,
)
__all__ = [
    "DetectionInputError",
    "DetectorConfig",
    "DetectorConfigError",
    "MaskTooSmallError",
    "detect_all_spaces",
    "detect_space_occupancy",
]
