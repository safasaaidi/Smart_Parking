"""M7 — détection et suppression des ombres (HSV)."""

from smart_parking.shadows.shadow_removal import (
    ShadowConfig,
    ShadowError,
    ShadowRemovalResult,
    detect_shadows,
    remove_shadows,
)

__all__ = [
    "ShadowConfig",
    "ShadowError",
    "ShadowRemovalResult",
    "detect_shadows",
    "remove_shadows",
]
