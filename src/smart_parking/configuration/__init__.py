"""M2 — chargement, validation et sauvegarde de la configuration des places."""

from smart_parking.configuration.space_loader import (
    ConfigurationError,
    ParkingSpacesConfig,
    ensure_unique_space_ids,
    load_spaces_config,
    parse_spaces_config,
    save_spaces_config,
)

__all__ = [
    "ConfigurationError",
    "ParkingSpacesConfig",
    "ensure_unique_space_ids",
    "load_spaces_config",
    "parse_spaces_config",
    "save_spaces_config",
]
