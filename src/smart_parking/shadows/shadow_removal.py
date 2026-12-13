"""M7 — détection et suppression des ombres dans l'espace HSV.

Une ombre portée assombrit une zone sans changer fortement sa teinte ni sa
saturation. Le module compare une frame BGR à une image de référence (parking
vide ou fond appris) et marque les pixels qui vérifient :

- un rapport d'intensité ``V`` dans une plage d'assombrissement ;
- une différence de saturation limitée ;
- une différence de teinte limitée, circulaire sur les 180 niveaux OpenCV.

La suppression peut remplacer les pixels d'ombre par le fond ou les reconstruire
par inpainting. Cette étape est optionnelle : elle améliore la robustesse de M4
au soleil rasant, mais ne remplace pas une calibration par caméra.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np

__all__ = [
    "ShadowConfig",
    "ShadowError",
    "ShadowRemovalResult",
    "detect_shadows",
    "remove_shadows",
]


class ShadowError(ValueError):
    """Image ou configuration de gestion des ombres invalide."""


@dataclass(frozen=True)
class ShadowConfig:
    """Paramètres M7 validés.

    ``min_value_ratio`` et ``max_value_ratio`` bornent ``V_frame / V_fond``.
    Une ombre est plus sombre que le fond, donc le rapport reste généralement
    inférieur à 1.
    """

    min_value_ratio: float = 0.35
    max_value_ratio: float = 0.98
    max_saturation_difference: int = 60
    max_hue_difference: int = 25
    morph_kernel_size: int = 3
    morph_iterations: int = 1
    min_shadow_area: int = 25

    def __post_init__(self) -> None:
        for name in ("min_value_ratio", "max_value_ratio"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ShadowError(f"{name} doit être un nombre réel.")
        if not 0.0 <= float(self.min_value_ratio) < float(self.max_value_ratio) <= 1.0:
            raise ShadowError(
                "Les rapports d'intensité doivent vérifier "
                "0 <= min_value_ratio < max_value_ratio <= 1."
            )
        if not 0 <= int(self.max_saturation_difference) <= 255:
            raise ShadowError("max_saturation_difference doit être compris entre 0 et 255.")
        if not 0 <= int(self.max_hue_difference) <= 90:
            raise ShadowError("max_hue_difference doit être compris entre 0 et 90.")
        if int(self.morph_kernel_size) < 1 or int(self.morph_kernel_size) % 2 == 0:
            raise ShadowError("morph_kernel_size doit être un entier impair >= 1.")
        if int(self.morph_iterations) < 0:
            raise ShadowError("morph_iterations doit être positif ou nul.")
        if int(self.min_shadow_area) < 0:
            raise ShadowError("min_shadow_area doit être positif ou nul.")

    def to_dict(self) -> dict[str, object]:
        return {
            "min_value_ratio": float(self.min_value_ratio),
            "max_value_ratio": float(self.max_value_ratio),
            "max_saturation_difference": int(self.max_saturation_difference),
            "max_hue_difference": int(self.max_hue_difference),
            "morph_kernel_size": int(self.morph_kernel_size),
            "morph_iterations": int(self.morph_iterations),
            "min_shadow_area": int(self.min_shadow_area),
        }


@dataclass(frozen=True)
class ShadowRemovalResult:
    """Image corrigée, masque d'ombre et proportion de pixels corrigés."""

    image: np.ndarray
    mask: np.ndarray
    shadow_ratio: float

    @property
    def shadow_pixels(self) -> int:
        return int(np.count_nonzero(self.mask))


def _validate_bgr(image: np.ndarray, *, name: str) -> None:
    if not isinstance(image, np.ndarray):
        raise ShadowError(
            f"{name} doit être un numpy.ndarray, reçu {type(image).__name__}."
        )
    if image.dtype != np.uint8:
        raise ShadowError(f"{name} doit être de type uint8 (reçu {image.dtype}).")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ShadowError(
            f"{name} doit être une image BGR 3 canaux (forme reçue : {image.shape})."
        )


def _filter_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            filtered[labels == label] = 255
    return filtered


def detect_shadows(
    frame_bgr: np.ndarray,
    background_bgr: np.ndarray,
    config: ShadowConfig | None = None,
) -> np.ndarray:
    """Retourne un masque ``uint8`` (0/255) des pixels considérés comme ombre."""

    params = config or ShadowConfig()
    if not isinstance(params, ShadowConfig):
        raise ShadowError("config doit être une ShadowConfig.")
    _validate_bgr(frame_bgr, name="frame_bgr")
    _validate_bgr(background_bgr, name="background_bgr")
    if frame_bgr.shape != background_bgr.shape:
        raise ShadowError(
            "La frame et le fond doivent avoir exactement la même forme : "
            f"{frame_bgr.shape} vs {background_bgr.shape}."
        )

    frame_hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    background_hsv = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2HSV)

    frame_h, frame_s, frame_v = cv2.split(frame_hsv)
    background_h, background_s, background_v = cv2.split(background_hsv)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = frame_v.astype(np.float32) / np.maximum(
            background_v.astype(np.float32), 1.0
        )

    value_mask = (
        (frame_v < background_v)
        & (ratio >= float(params.min_value_ratio))
        & (ratio <= float(params.max_value_ratio))
    )

    saturation_diff = np.abs(frame_s.astype(np.int16) - background_s.astype(np.int16))
    saturation_mask = saturation_diff <= int(params.max_saturation_difference)

    hue_diff = np.abs(frame_h.astype(np.int16) - background_h.astype(np.int16))
    hue_diff = np.minimum(hue_diff, 180 - hue_diff)
    hue_mask = hue_diff <= int(params.max_hue_difference)

    mask = np.where(value_mask & saturation_mask & hue_mask, 255, 0).astype(np.uint8)

    kernel_size = int(params.morph_kernel_size)
    if kernel_size > 1 and int(params.morph_iterations) > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=int(params.morph_iterations),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=int(params.morph_iterations),
        )
    return _filter_small_components(mask, int(params.min_shadow_area))


def remove_shadows(
    frame_bgr: np.ndarray,
    background_bgr: np.ndarray,
    config: ShadowConfig | None = None,
    *,
    fill: str = "background",
    inpaint_radius: float = 3.0,
) -> ShadowRemovalResult:
    """Corrige les ombres détectées.

    ``fill="background"`` remplace les pixels d'ombre par le fond de référence.
    ``fill="inpaint"`` reconstruit la zone à partir de la frame courante. Le
    second mode est plus coûteux et peut inventer de la texture ; il reste utile
    quand aucun fond couleur fiable n'est disponible.
    """

    if fill not in {"background", "inpaint"}:
        raise ShadowError("fill doit valoir 'background' ou 'inpaint'.")
    if isinstance(inpaint_radius, bool) or float(inpaint_radius) <= 0:
        raise ShadowError("inpaint_radius doit être strictement positif.")

    mask = detect_shadows(frame_bgr, background_bgr, config)
    if fill == "background":
        corrected = frame_bgr.copy()
        corrected[mask > 0] = background_bgr[mask > 0]
    else:
        corrected = cv2.inpaint(
            frame_bgr,
            mask,
            float(inpaint_radius),
            cv2.INPAINT_TELEA,
        )
    shadow_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return ShadowRemovalResult(
        image=corrected,
        mask=mask,
        shadow_ratio=shadow_ratio,
    )
