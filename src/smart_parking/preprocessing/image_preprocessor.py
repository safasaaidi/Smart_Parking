"""M3 — prétraitement des images pour le détecteur d'occupation.

Le pipeline recommandé est : conversion en niveaux de gris, égalisation locale
des contrastes (CLAHE), puis lissage gaussien. Chaque étape est optionnelle et
configurable. Le même prétraitement doit être appliqué à la frame courante et à
la référence vide pour que leur différence reste comparable.

Aucun redimensionnement implicite n'est effectué : M4 exige une frame et une
référence de mêmes dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import cv2
import numpy as np

__all__ = [
    "ImagePreprocessor",
    "PreprocessConfig",
    "PreprocessError",
    "preprocess_image",
    "to_grayscale",
]


class PreprocessError(ValueError):
    """Configuration ou image de prétraitement invalide."""


@dataclass(frozen=True)
class PreprocessConfig:
    """Paramètres M3, volontairement simples et sérialisables.

    - ``clahe_clip_limit`` : limite de contraste local (typiquement 1.5 à 4) ;
    - ``clahe_tile_grid_size`` : découpage ``(colonnes, lignes)`` pour CLAHE ;
    - ``blur_kernel_size`` : noyau gaussien impair, ``1`` désactive le flou ;
    - ``blur_sigma`` : écart-type gaussien ; ``0`` laisse OpenCV le calculer.
    """

    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    use_blur: bool = True
    blur_kernel_size: int = 5
    blur_sigma: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.use_clahe, bool) or not isinstance(self.use_blur, bool):
            raise PreprocessError("use_clahe et use_blur doivent être des booléens.")
        if not isinstance(self.clahe_clip_limit, Real) or isinstance(
            self.clahe_clip_limit, bool
        ):
            raise PreprocessError("clahe_clip_limit doit être un nombre réel.")
        if float(self.clahe_clip_limit) <= 0:
            raise PreprocessError("clahe_clip_limit doit être strictement positif.")
        grid = self.clahe_tile_grid_size
        if (
            not isinstance(grid, (tuple, list))
            or len(grid) != 2
            or any(isinstance(v, bool) or not isinstance(v, Integral) or int(v) < 1 for v in grid)
        ):
            raise PreprocessError(
                "clahe_tile_grid_size doit être une paire d'entiers positifs."
            )
        if int(self.blur_kernel_size) < 1 or int(self.blur_kernel_size) % 2 == 0:
            raise PreprocessError("blur_kernel_size doit être un entier impair >= 1.")
        if not isinstance(self.blur_sigma, Real) or isinstance(self.blur_sigma, bool):
            raise PreprocessError("blur_sigma doit être un nombre réel.")
        if float(self.blur_sigma) < 0:
            raise PreprocessError("blur_sigma doit être positif ou nul.")

    def to_dict(self) -> dict[str, object]:
        return {
            "use_clahe": self.use_clahe,
            "clahe_clip_limit": float(self.clahe_clip_limit),
            "clahe_tile_grid_size": list(self.clahe_tile_grid_size),
            "use_blur": self.use_blur,
            "blur_kernel_size": int(self.blur_kernel_size),
            "blur_sigma": float(self.blur_sigma),
        }


def _validate_image(image: np.ndarray, *, name: str = "image") -> None:
    if not isinstance(image, np.ndarray):
        raise PreprocessError(
            f"{name} doit être un numpy.ndarray, reçu {type(image).__name__}."
        )
    if image.dtype != np.uint8:
        raise PreprocessError(
            f"{name} doit être de type uint8 (reçu {image.dtype})."
        )
    if image.ndim == 2:
        return
    if image.ndim == 3 and image.shape[2] in (1, 3, 4):
        return
    raise PreprocessError(
        f"{name} doit être une image 2D ou 3D à 1, 3 ou 4 canaux "
        f"(forme reçue : {image.shape})."
    )


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convertit une image BGR/BGRA en niveaux de gris ``uint8`` 2D."""

    _validate_image(image)
    if image.ndim == 2:
        return np.ascontiguousarray(image)
    channels = int(image.shape[2])
    if channels == 1:
        return np.ascontiguousarray(image[:, :, 0])
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise PreprocessError(f"Nombre de canaux non supporté : {channels}.")


def _apply_clahe(gray: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    grid = (int(config.clahe_tile_grid_size[0]), int(config.clahe_tile_grid_size[1]))
    clahe = cv2.createCLAHE(
        clipLimit=float(config.clahe_clip_limit),
        tileGridSize=grid,
    )
    return clahe.apply(gray)


def preprocess_image(
    image: np.ndarray,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Applique le pipeline M3 à une image unique."""

    params = config or PreprocessConfig()
    if not isinstance(params, PreprocessConfig):
        raise PreprocessError("config doit être une PreprocessConfig.")
    gray = to_grayscale(image)
    if params.use_clahe:
        gray = _apply_clahe(gray, params)
    if params.use_blur and int(params.blur_kernel_size) > 1:
        kernel = int(params.blur_kernel_size)
        gray = cv2.GaussianBlur(
            gray,
            (kernel, kernel),
            float(params.blur_sigma),
        )
    return np.ascontiguousarray(gray)


class ImagePreprocessor:
    """Applique et réutilise une configuration M3 cohérente."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        if config is not None and not isinstance(config, PreprocessConfig):
            raise PreprocessError("config doit être une PreprocessConfig.")
        self._config = config or PreprocessConfig()

    @property
    def config(self) -> PreprocessConfig:
        return self._config

    def process(self, image: np.ndarray) -> np.ndarray:
        return preprocess_image(image, self._config)

    def process_pair(
        self,
        frame: np.ndarray,
        reference: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Prétraite frame et référence avec exactement les mêmes paramètres.

        Les deux images d'entrée doivent avoir les mêmes dimensions. Aucun
        redimensionnement n'est effectué.
        """

        _validate_image(frame, name="frame")
        _validate_image(reference, name="reference")
        if frame.shape[:2] != reference.shape[:2]:
            raise PreprocessError(
                "La frame et la référence doivent avoir les mêmes dimensions : "
                f"{frame.shape[:2]} vs {reference.shape[:2]}."
            )
        return self.process(frame), self.process(reference)
