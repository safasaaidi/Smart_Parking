"""Mesures d'image pour une place de parking (M4).

Toutes les mesures sont calculées **uniquement dans le polygone** de la place.
Le module ne prend pas de décision : il fournit des indicateurs bruts et
nettoyés, réutilisables par la décision et par les diagnostics du dashboard.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from smart_parking.common.geometry import polygon_area
from smart_parking.detection.config import DetectorConfig
from smart_parking.detection.validation import MaskTooSmallError


@dataclass(frozen=True)
class SpaceMeasurements:
    """Indicateurs mesurés dans une place pour une frame donnée."""

    polygon_area_px: float
    mask_pixels: int
    mean_intensity: float
    std_intensity: float
    edge_pixels: int
    edge_density: float
    diff_mean: float
    diff_median: float
    diff_std: float
    diff_changed_pixels_raw: int
    diff_changed_ratio_raw: float
    diff_changed_pixels: int
    diff_changed_ratio: float
    canny_low: int
    canny_high: int
    pixel_diff_threshold: int

    def as_dict(self) -> dict[str, Any]:
        """Dictionnaire JSON-compatible destiné à ``OccupancyResult.metrics``."""

        return {key: value for key, value in asdict(self).items()}


def create_space_mask(
    shape: Sequence[int],
    polygon: Sequence[Sequence[int]],
    *,
    erode_px: int = 0,
) -> np.ndarray:
    """Crée un masque binaire ``uint8`` (0/255) limité au polygone."""

    mask = np.zeros((int(shape[0]), int(shape[1])), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
    if erode_px > 0:
        kernel_size = 2 * int(erode_px) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.erode(mask, kernel, iterations=1)
    return mask


def clean_changed_mask(
    changed_mask: np.ndarray,
    config: DetectorConfig,
) -> np.ndarray:
    """Nettoie le masque des pixels changés (ouverture puis fermeture)."""

    if not config.morphology_enabled:
        return changed_mask
    if config.morph_kernel_size <= 1:
        return changed_mask

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (int(config.morph_kernel_size), int(config.morph_kernel_size)),
    )
    cleaned = changed_mask
    if config.morph_open_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_OPEN,
            kernel,
            iterations=int(config.morph_open_iterations),
        )
    if config.morph_close_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=int(config.morph_close_iterations),
        )
    return cleaned


def measure_space(
    frame_gray: np.ndarray,
    reference_gray: np.ndarray,
    polygon: Sequence[Sequence[int]],
    config: DetectorConfig,
) -> SpaceMeasurements:
    """Calcule les mesures de la place, sans interprétation d'occupation."""

    mask = create_space_mask(frame_gray.shape, polygon, erode_px=config.mask_erode_px)
    mask_bool = mask == 255
    mask_pixels = int(np.count_nonzero(mask_bool))
    polygon_area_px = polygon_area(polygon)
    if mask_pixels < config.min_mask_pixels:
        raise MaskTooSmallError(mask_pixels, config.min_mask_pixels, polygon_area_px)

    roi_pixels = frame_gray[mask_bool]
    mean_intensity = float(np.mean(roi_pixels, dtype=np.float64))
    std_intensity = float(np.std(roi_pixels, dtype=np.float64))

    edges = cv2.Canny(frame_gray, int(config.canny_low), int(config.canny_high))
    edge_pixels = int(np.count_nonzero(edges[mask_bool]))
    edge_density = edge_pixels / mask_pixels

    diff = cv2.absdiff(frame_gray, reference_gray)
    diff_roi = diff[mask_bool]
    changed_raw = np.where(diff >= config.pixel_diff_threshold, 255, 0).astype(np.uint8)
    changed_clean = clean_changed_mask(changed_raw, config)

    changed_pixels_raw = int(np.count_nonzero(changed_raw[mask_bool]))
    changed_pixels = int(np.count_nonzero(changed_clean[mask_bool]))

    return SpaceMeasurements(
        polygon_area_px=float(polygon_area_px),
        mask_pixels=mask_pixels,
        mean_intensity=mean_intensity,
        std_intensity=std_intensity,
        edge_pixels=edge_pixels,
        edge_density=float(edge_density),
        diff_mean=float(np.mean(diff_roi, dtype=np.float64)),
        diff_median=float(np.median(diff_roi)),
        diff_std=float(np.std(diff_roi, dtype=np.float64)),
        diff_changed_pixels_raw=changed_pixels_raw,
        diff_changed_ratio_raw=float(changed_pixels_raw / mask_pixels),
        diff_changed_pixels=changed_pixels,
        diff_changed_ratio=float(changed_pixels / mask_pixels),
        canny_low=int(config.canny_low),
        canny_high=int(config.canny_high),
        pixel_diff_threshold=int(config.pixel_diff_threshold),
    )
