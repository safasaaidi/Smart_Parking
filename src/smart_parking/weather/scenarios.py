"""M10 — scénarios météo **synthétiques** pour tester la robustesse.

M10 ne prétend pas mesurer la météo réelle ni corriger une image de caméra. Le
module génère des variantes contrôlées d'une image (pluie, brouillard, nuit,
neige) afin de vérifier que le prétraitement et le détecteur restent explicables
dans des conditions dégradées.

Toutes les images produites sont synthétiques et doivent être étiquetées comme
telles. Aucune performance réelle ne peut être déduite de ces variantes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

__all__ = [
    "WEATHER_CONDITIONS",
    "WeatherCondition",
    "WeatherConfig",
    "WeatherError",
    "apply_weather",
    "describe_weather",
    "generate_weather_variants",
]

WeatherCondition = Literal["clear", "rain", "fog", "night", "snow"]

WEATHER_CONDITIONS: tuple[WeatherCondition, ...] = (
    "clear",
    "rain",
    "fog",
    "night",
    "snow",
)

_DESCRIPTIONS: dict[str, str] = {
    "clear": "Image inchangée (référence du scénario).",
    "rain": "Assombrissement léger et traînées diagonales claires.",
    "fog": "Voile blanc et léger flou global.",
    "night": "Baisse de luminosité et de contraste.",
    "snow": "Légère surexposition et points blancs dispersés.",
}


class WeatherError(ValueError):
    """Condition météo, intensité ou image invalide."""


@dataclass(frozen=True)
class WeatherConfig:
    """Paramètres d'un scénario météo synthétique.

    ``intensity`` varie de 0 (effet nul ou presque) à 1 (effet marqué). ``seed``
    rend les effets aléatoires reproductibles.
    """

    condition: WeatherCondition = "clear"
    intensity: float = 0.5
    seed: int = 0

    def __post_init__(self) -> None:
        if self.condition not in WEATHER_CONDITIONS:
            raise WeatherError(
                f"Condition inconnue : {self.condition!r}. "
                f"Valeurs acceptées : {', '.join(WEATHER_CONDITIONS)}."
            )
        if isinstance(self.intensity, bool) or not isinstance(self.intensity, (int, float)):
            raise WeatherError("intensity doit être un nombre réel.")
        if not 0.0 <= float(self.intensity) <= 1.0:
            raise WeatherError("intensity doit être compris entre 0 et 1.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise WeatherError("seed doit être un entier.")

    def to_dict(self) -> dict[str, object]:
        return {
            "condition": self.condition,
            "intensity": float(self.intensity),
            "seed": int(self.seed),
        }


def describe_weather(condition: WeatherCondition) -> str:
    """Description lisible d'un scénario, pour les rapports et l'interface."""

    if condition not in _DESCRIPTIONS:
        raise WeatherError(f"Condition inconnue : {condition!r}.")
    return f"SYNTHÉTIQUE — {_DESCRIPTIONS[condition]}"


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise WeatherError(
            f"image doit être un numpy.ndarray, reçu {type(image).__name__}."
        )
    if image.dtype != np.uint8:
        raise WeatherError(f"image doit être de type uint8 (reçu {image.dtype}).")
    if image.ndim == 2:
        return
    if image.ndim == 3 and image.shape[2] == 3:
        return
    raise WeatherError(
        "image doit être une image 2D en niveaux de gris ou BGR 3 canaux "
        f"(forme reçue : {image.shape})."
    )


def _to_float(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _line_color(image: np.ndarray, value: int) -> int | tuple[int, int, int]:
    if image.ndim == 2:
        return int(value)
    return int(value), int(value), int(value)


def _apply_night(image: np.ndarray, intensity: float) -> np.ndarray:
    factor = 1.0 - 0.65 * intensity
    values = _to_float(image) * factor
    # Contraste légèrement réduit autour du gris moyen.
    values = 128.0 + (values - 128.0) * (1.0 - 0.25 * intensity)
    return _to_uint8(values)


def _apply_fog(image: np.ndarray, intensity: float) -> np.ndarray:
    alpha = 0.15 + 0.55 * intensity
    values = _to_float(image) * (1.0 - alpha) + 255.0 * alpha
    result = _to_uint8(values)
    kernel = 5 if intensity >= 0.5 else 3
    return cv2.GaussianBlur(result, (kernel, kernel), 0)


def _apply_rain(image: np.ndarray, intensity: float, rng: np.random.Generator) -> np.ndarray:
    values = _to_float(image) * (1.0 - 0.20 * intensity)
    result = _to_uint8(values)
    height, width = result.shape[:2]
    area = height * width
    drops = int(intensity * max(area / 400.0, 10.0))
    length = max(4, int(min(height, width) * 0.05))
    color = _line_color(result, 210)
    for _ in range(max(drops, 0)):
        x = int(rng.integers(0, max(width, 1)))
        y = int(rng.integers(0, max(height, 1)))
        cv2.line(
            result,
            (x, y),
            (min(x + length // 3, width - 1), min(y + length, height - 1)),
            color,
            1,
        )
    return result


def _apply_snow(image: np.ndarray, intensity: float, rng: np.random.Generator) -> np.ndarray:
    values = _to_float(image) * (1.0 + 0.10 * intensity)
    result = _to_uint8(values)
    height, width = result.shape[:2]
    area = height * width
    flakes = int(intensity * max(area / 1200.0, 8.0))
    color = _line_color(result, 255)
    for _ in range(max(flakes, 0)):
        x = int(rng.integers(0, max(width, 1)))
        y = int(rng.integers(0, max(height, 1)))
        radius = int(rng.integers(1, 3))
        cv2.circle(result, (x, y), radius, color, -1)
    return result


def apply_weather(
    image: np.ndarray,
    config: WeatherConfig | None = None,
) -> np.ndarray:
    """Retourne une variante météo synthétique de ``image``.

    La forme et le type sont conservés. ``clear`` retourne une copie inchangée.
    """

    params = config or WeatherConfig()
    if not isinstance(params, WeatherConfig):
        raise WeatherError("config doit être une WeatherConfig.")
    _validate_image(image)
    if params.condition == "clear" or float(params.intensity) == 0.0:
        return image.copy()

    intensity = float(params.intensity)
    rng = np.random.default_rng(int(params.seed))
    if params.condition == "night":
        return _apply_night(image, intensity)
    if params.condition == "fog":
        return _apply_fog(image, intensity)
    if params.condition == "rain":
        return _apply_rain(image, intensity, rng)
    if params.condition == "snow":
        return _apply_snow(image, intensity, rng)
    raise WeatherError(f"Condition non implémentée : {params.condition!r}.")


def generate_weather_variants(
    image: np.ndarray,
    *,
    intensity: float = 0.5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Génère toutes les variantes M10 pour une image, avec des seeds distincts.

    Le résultat est un dictionnaire ``condition -> image``. Les clés suivent
    :data:`WEATHER_CONDITIONS`.
    """

    _validate_image(image)
    variants: dict[str, np.ndarray] = {}
    for offset, condition in enumerate(WEATHER_CONDITIONS):
        config = WeatherConfig(
            condition=condition,
            intensity=intensity,
            seed=int(seed) + offset,
        )
        variants[condition] = apply_weather(image, config)
    return variants
