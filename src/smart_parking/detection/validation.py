"""Validation des entrées du détecteur M4."""

from __future__ import annotations

from numbers import Integral
from typing import Sequence

import numpy as np

from smart_parking.common.geometry import (
    PolygonError,
    image_size_from_shape,
    scale_polygon,
    validate_polygon,
)
from smart_parking.common.models import Space


class DetectionInputError(ValueError):
    """Entrée image/espace invalide pour le détecteur d'occupation."""


class MaskTooSmallError(ValueError):
    """Le masque utile de la place est trop petit pour une décision fiable."""

    def __init__(self, mask_pixels: int, min_pixels: int, polygon_area: float | None = None):
        self.mask_pixels = int(mask_pixels)
        self.min_pixels = int(min_pixels)
        self.polygon_area = None if polygon_area is None else float(polygon_area)
        detail = f"masque utile = {self.mask_pixels} px, minimum = {self.min_pixels} px"
        if self.polygon_area is not None:
            detail += f", aire du polygone = {self.polygon_area:.2f} px²"
        super().__init__(f"Place trop petite ou masque vide ({detail}).")


def validate_gray_image(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Valide une image en niveaux de gris 8 bits de type ``numpy.ndarray``."""

    if not isinstance(image, np.ndarray):
        raise DetectionInputError(f"{name} doit être un numpy.ndarray, reçu {type(image).__name__}.")
    if image.ndim != 2:
        if image.ndim == 3:
            raise DetectionInputError(
                f"{name} doit être en niveaux de gris (2 dimensions), reçu "
                f"{image.shape}. Convertissez avec cv2.cvtColor(..., cv2.COLOR_BGR2GRAY) "
                "dans M3 ou avant l'appel."
            )
        raise DetectionInputError(f"{name} doit avoir 2 dimensions, reçu {image.ndim}.")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise DetectionInputError(f"{name} est vide ({image.shape}).")
    if image.dtype != np.uint8:
        raise DetectionInputError(
            f"{name} doit être de type uint8 (0-255), reçu {image.dtype}."
        )
    return image


def validate_frame_and_reference(
    frame_gray: np.ndarray, empty_reference_gray: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Valide la frame et la référence, puis vérifie leur compatibilité."""

    if empty_reference_gray is None:
        raise DetectionInputError(
            "La référence vide est obligatoire pour M4. "
            "Une place ne doit pas être jugée sans référence compatible."
        )
    frame = validate_gray_image(frame_gray, "frame_gray")
    reference = validate_gray_image(empty_reference_gray, "empty_reference_gray")
    if frame.shape != reference.shape:
        raise DetectionInputError(
            "Dimensions incompatibles entre la frame et la référence : "
            f"{frame.shape} != {reference.shape}. Redimensionnez explicitement "
            "ou utilisez une référence acquise à la même résolution."
        )
    return frame, reference


def validate_polygon_reference_size(
    polygon_reference_size: Sequence[int] | None,
) -> tuple[int, int] | None:
    """Valide ``(largeur, hauteur)`` de la résolution des polygones."""

    if polygon_reference_size is None:
        return None
    if isinstance(polygon_reference_size, (str, bytes)) or len(polygon_reference_size) != 2:
        raise DetectionInputError(
            "polygon_reference_size doit être une paire (largeur, hauteur)."
        )
    width, height = polygon_reference_size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, Integral)
        or not isinstance(height, Integral)
        or int(width) <= 0
        or int(height) <= 0
    ):
        raise DetectionInputError(
            "polygon_reference_size doit contenir deux entiers strictement positifs."
        )
    return int(width), int(height)


def resolve_space_polygon(
    space: Space,
    frame_shape: Sequence[int],
    polygon_reference_size: Sequence[int] | None = None,
    *,
    min_area: float = 1.0,
) -> list[tuple[int, int]]:
    """Valide et, si demandé, met explicitement le polygone à l'échelle de la frame."""

    if not isinstance(space, Space):
        raise DetectionInputError(
            f"space doit être une instance de Space, reçu {type(space).__name__}."
        )
    if not isinstance(space.space_id, str) or not space.space_id.strip():
        raise DetectionInputError("space.space_id doit être une chaîne non vide.")
    if not isinstance(space.available, bool):
        raise DetectionInputError("space.available doit être un booléen.")

    reference_size = validate_polygon_reference_size(polygon_reference_size)
    target_size = image_size_from_shape(frame_shape)

    try:
        if reference_size is not None and reference_size != target_size:
            polygon = scale_polygon(space.polygon, reference_size, target_size)
        else:
            polygon = list(space.polygon)
        return validate_polygon(
            polygon,
            frame_shape,
            min_area=min_area,
            require_inside=True,
        )
    except PolygonError as exc:
        raise DetectionInputError(f"Place '{space.space_id}' : {exc}") from exc


def validate_unique_space_ids(spaces: Sequence[Space]) -> None:
    """Refuse les doublons d'identifiants dans une collection de places."""

    seen: set[str] = set()
    duplicates: set[str] = set()
    for space in spaces:
        if not isinstance(space, Space):
            raise DetectionInputError(
                f"Chaque place doit être un Space, reçu {type(space).__name__}."
            )
        if space.space_id in seen:
            duplicates.add(space.space_id)
        seen.add(space.space_id)
    if duplicates:
        raise DetectionInputError(
            "Identifiants de places dupliqués : " + ", ".join(sorted(duplicates))
        )
