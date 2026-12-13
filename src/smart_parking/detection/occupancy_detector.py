"""M4 — détection d'occupation d'une place de parking.

API principale (compatible avec le squelette existant) :

    detect_space_occupancy(frame_gray, empty_reference_gray, space)

Le détecteur isole le polygone, mesure la différence avec une référence vide,
l'écart-type et la densité de contours, nettoie le masque de changement, puis
applique une décision par votes (voir ``detection.decision``).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from smart_parking.common.models import OccupancyResult, Space, utc_now
from smart_parking.detection.config import DetectorConfig, DetectorConfigError
from smart_parking.detection.decision import DecisionOutcome, decide_status
from smart_parking.detection.measurements import SpaceMeasurements, measure_space
from smart_parking.detection.validation import (
    DetectionInputError,
    MaskTooSmallError,
    resolve_space_polygon,
    validate_frame_and_reference,
    validate_gray_image,
    validate_polygon_reference_size,
    validate_unique_space_ids,
)

__all__ = [
    "DetectionInputError",
    "DetectorConfig",
    "DetectorConfigError",
    "MaskTooSmallError",
    "detect_all_spaces",
    "detect_space_occupancy",
]


def _unavailable_result(space: Space) -> OccupancyResult:
    return OccupancyResult(
        space_id=space.space_id,
        status="unavailable",
        timestamp=utc_now(),
        confidence=None,
        metrics={
            "reason": "space_unavailable",
            "message": "La place est marquée indisponible dans la configuration.",
        },
    )


def _too_small_result(space: Space, error: MaskTooSmallError) -> OccupancyResult:
    return OccupancyResult(
        space_id=space.space_id,
        status="uncertain",
        timestamp=utc_now(),
        confidence=None,
        metrics={
            "reason": "mask_too_small",
            "error": str(error),
            "mask_pixels": error.mask_pixels,
            "min_mask_pixels": error.min_pixels,
            "polygon_area_px": error.polygon_area,
        },
    )


def _measurement_metrics(
    measurements: SpaceMeasurements,
    decision: DecisionOutcome,
) -> dict[str, object]:
    metrics: dict[str, object] = measurements.as_dict()
    metrics["decision"] = decision.to_metrics()
    metrics["status_source"] = "empty_reference_difference+intrinsic"
    metrics["confidence_note"] = (
        "confidence=None : aucune calibration sur données annotées n'a été validée."
    )
    return metrics


def analyze_space(
    frame_gray: np.ndarray,
    empty_reference_gray: np.ndarray,
    space: Space,
    config: DetectorConfig | None = None,
    *,
    polygon_reference_size: Sequence[int] | None = None,
) -> OccupancyResult:
    """Analyse une place et retourne un :class:`OccupancyResult` justifié.

    Paramètres
    ----------
    frame_gray:
        Frame prétraitée en niveaux de gris, ``numpy.ndarray`` ``uint8`` 2D.
    empty_reference_gray:
        Référence du parking vide, même dimensions que ``frame_gray``.
    space:
        Place à analyser. Si ``available`` est faux, aucun calcul d'image n'est
        effectué et le statut vaut ``unavailable``.
    config:
        Paramètres M4 ; ``DetectorConfig()`` par défaut.
    polygon_reference_size:
        Résolution ``(largeur, hauteur)`` dans laquelle le polygone est exprimé.
        Si elle diffère de la frame, la mise à l'échelle est explicite.
    """

    if not isinstance(space, Space):
        raise DetectionInputError(
            f"space doit être une instance de Space, reçu {type(space).__name__}."
        )
    if not isinstance(space.space_id, str) or not space.space_id.strip():
        raise DetectionInputError("space.space_id doit être une chaîne non vide.")
    if not isinstance(space.available, bool):
        raise DetectionInputError("space.available doit être un booléen.")

    if not space.available:
        return _unavailable_result(space)

    detector_config = config or DetectorConfig()
    if not isinstance(detector_config, DetectorConfig):
        raise DetectionInputError(
            "config doit être une instance de DetectorConfig."
        )

    frame, reference = validate_frame_and_reference(frame_gray, empty_reference_gray)
    polygon = resolve_space_polygon(
        space,
        frame.shape,
        polygon_reference_size,
        min_area=float(detector_config.min_mask_pixels),
    )

    try:
        measurements = measure_space(frame, reference, polygon, detector_config)
    except MaskTooSmallError as exc:
        return _too_small_result(space, exc)

    decision = decide_status(measurements, detector_config)
    return OccupancyResult(
        space_id=space.space_id,
        status=decision.status,
        timestamp=utc_now(),
        confidence=None,
        metrics=_measurement_metrics(measurements, decision),
    )


def detect_space_occupancy(
    frame_gray: np.ndarray,
    empty_reference_gray: np.ndarray,
    space: Space,
    config: DetectorConfig | None = None,
    *,
    polygon_reference_size: Sequence[int] | None = None,
) -> OccupancyResult:
    """Alias public historique de :func:`analyze_space` (interface du squelette)."""

    return analyze_space(
        frame_gray,
        empty_reference_gray,
        space,
        config,
        polygon_reference_size=polygon_reference_size,
    )


def detect_all_spaces(
    frame_gray: np.ndarray,
    empty_reference_gray: np.ndarray,
    spaces: Sequence[Space],
    config: DetectorConfig | None = None,
    *,
    polygon_reference_size: Sequence[int] | None = None,
    continue_on_error: bool = False,
) -> list[OccupancyResult]:
    """Analyse plusieurs places indépendamment.

    Les images et la référence sont validées une seule fois. Les places
    indisponibles sont retournées avec ``unavailable`` sans analyse de pixels.

    ``continue_on_error=True`` transforme une erreur locale (polygone invalide,
    place trop petite) en résultat ``uncertain`` au lieu d'interrompre tout le
    parking. Par défaut, l'erreur est propagée pour ne pas masquer une
    configuration incorrecte.
    """

    if isinstance(spaces, (str, bytes)) or not hasattr(spaces, "__iter__"):
        raise DetectionInputError("spaces doit être une séquence de Space.")
    spaces_list = list(spaces)
    validate_unique_space_ids(spaces_list)

    detector_config = config or DetectorConfig()
    if not isinstance(detector_config, DetectorConfig):
        raise DetectionInputError("config doit être une instance de DetectorConfig.")
    validate_polygon_reference_size(polygon_reference_size)

    # Valider les images une seule fois, sauf si toutes les places sont
    # indisponibles : dans ce cas aucun pixel n'est nécessaire.
    frame: np.ndarray | None = None
    reference: np.ndarray | None = None
    if any(space.available for space in spaces_list):
        frame, reference = validate_frame_and_reference(frame_gray, empty_reference_gray)

    results: list[OccupancyResult] = []
    for space in spaces_list:
        if not space.available:
            results.append(_unavailable_result(space))
            continue
        assert frame is not None and reference is not None
        try:
            results.append(
                analyze_space(
                    frame,
                    reference,
                    space,
                    detector_config,
                    polygon_reference_size=polygon_reference_size,
                )
            )
        except DetectionInputError as exc:
            if not continue_on_error:
                raise
            results.append(
                OccupancyResult(
                    space_id=space.space_id,
                    status="uncertain",
                    timestamp=utc_now(),
                    confidence=None,
                    metrics={
                        "reason": "input_error",
                        "error": str(exc),
                    },
                )
            )
    return results
