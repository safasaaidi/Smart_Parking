"""Configuration du détecteur d'occupation M4.

Les valeurs par défaut sont des **points de départ** issus de l'analyse des
images d'expérimentation du dépôt (place rouge/bleue, résolution 1712x918).
Elles ne constituent pas une calibration universelle : chaque caméra doit être
recalibrée sur quelques images libres/occupées annotées.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


class DetectorConfigError(ValueError):
    """Configuration du détecteur invalide."""


@dataclass(frozen=True)
class DetectorConfig:
    """Paramètres configurables de l'analyse d'une place.

    Indicateurs :
    - différence à la référence vide (moyenne et proportion de pixels changés) ;
    - écart-type des intensités dans la place ;
    - densité de contours Canny.

    Chaque indicateur vote ``free``, ``occupied`` ou ``abstention``. La décision
    finale est prise par nombre de votes minimal, ce qui reste explicable et
    testable (pas de score de confiance artificiel).
    """

    # Seuil de différence pixel à pixel (0-255) avant morphologie.
    pixel_diff_threshold: int = 20
    # Bandes de décision sur la proportion de pixels réellement changés.
    diff_ratio_free: float = 0.02
    diff_ratio_occupied: float = 0.08
    # Bandes de décision sur la différence absolue moyenne dans la place.
    diff_mean_free: float = 5.0
    diff_mean_occupied: float = 12.0
    # Bandes de décision sur l'écart-type des intensités de la place.
    std_free: float = 30.0
    std_occupied: float = 35.0
    # Bandes de décision sur la densité de contours (0-1).
    edge_density_free: float = 0.05
    edge_density_occupied: float = 0.45
    # Nombre minimal de votes concordants pour une décision ferme.
    min_free_votes: int = 2
    min_occupied_votes: int = 2
    enable_edge_vote: bool = True

    # Paramètres Canny et nettoyage morphologique.
    canny_low: int = 50
    canny_high: int = 150
    mask_erode_px: int = 0
    morphology_enabled: bool = True
    morph_kernel_size: int = 5
    morph_open_iterations: int = 1
    morph_close_iterations: int = 1

    # Une place dont le masque utile est trop petit n'est pas jugeable.
    min_mask_pixels: int = 50

    def __post_init__(self) -> None:
        errors: list[str] = []

        if not 0 <= int(self.pixel_diff_threshold) <= 255:
            errors.append("pixel_diff_threshold doit être compris entre 0 et 255.")
        for name in ("diff_ratio_free", "diff_ratio_occupied", "edge_density_free", "edge_density_occupied"):
            value = getattr(self, name)
            if not 0.0 <= float(value) <= 1.0:
                errors.append(f"{name} doit être compris entre 0 et 1.")
        if not float(self.diff_ratio_free) < float(self.diff_ratio_occupied):
            errors.append("diff_ratio_free doit être strictement inférieur à diff_ratio_occupied.")
        if not float(self.diff_mean_free) < float(self.diff_mean_occupied):
            errors.append("diff_mean_free doit être strictement inférieur à diff_mean_occupied.")
        if not float(self.std_free) < float(self.std_occupied):
            errors.append("std_free doit être strictement inférieur à std_occupied.")
        if float(self.edge_density_free) >= float(self.edge_density_occupied):
            errors.append("edge_density_free doit être strictement inférieur à edge_density_occupied.")
        if not 1 <= int(self.min_free_votes) <= 4:
            errors.append("min_free_votes doit être compris entre 1 et 4.")
        if not 1 <= int(self.min_occupied_votes) <= 4:
            errors.append("min_occupied_votes doit être compris entre 1 et 4.")
        if not 0 <= int(self.canny_low) < int(self.canny_high) <= 255:
            errors.append("Les seuils Canny doivent vérifier 0 <= canny_low < canny_high <= 255.")
        if int(self.mask_erode_px) < 0:
            errors.append("mask_erode_px doit être positif ou nul.")
        if int(self.min_mask_pixels) < 1:
            errors.append("min_mask_pixels doit être supérieur ou égal à 1.")
        if self.morphology_enabled:
            if int(self.morph_kernel_size) < 1 or int(self.morph_kernel_size) % 2 == 0:
                errors.append("morph_kernel_size doit être un entier impair >= 1.")
            if int(self.morph_open_iterations) < 0 or int(self.morph_close_iterations) < 0:
                errors.append("Les itérations morphologiques doivent être positives ou nulles.")

        if errors:
            raise DetectorConfigError(" ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        """Retourne une copie sérialisable de la configuration."""

        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "DetectorConfig":
        """Construit une configuration depuis un dictionnaire JSON.

        Les clés inconnues sont refusées pour détecter les fautes de frappe.
        """

        if not isinstance(values, dict):
            raise DetectorConfigError("La configuration doit être un dictionnaire.")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise DetectorConfigError(
                "Clés de configuration inconnues : " + ", ".join(unknown)
            )
        return cls(**values)
