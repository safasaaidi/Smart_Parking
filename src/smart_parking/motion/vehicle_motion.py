"""M8 — détection de mouvement et comptage de flux.

MOG2 apprend un fond statistique et retourne un masque de premier plan. Les
composantes connexes sont filtrées par aire puis exposées sous forme de boîtes
et de centroïdes. Un compteur optionnel suit les centroïdes et compte les
franchissements d'une ligne virtuelle.

Limite importante : MOG2 détecte le **mouvement**, pas l'occupation d'un
véhicule stationnaire. M8 ne remplace jamais M4.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np

__all__ = [
    "Crossing",
    "MotionComponent",
    "MotionConfig",
    "MotionCounter",
    "MotionCounterConfig",
    "MotionDetector",
    "MotionError",
    "MotionResult",
]


class MotionError(ValueError):
    """Frame, configuration ou composante de mouvement invalide."""


@dataclass(frozen=True)
class MotionConfig:
    """Paramètres MOG2 et filtrage des composantes."""

    history: int = 500
    var_threshold: float = 16.0
    detect_shadows: bool = True
    learning_rate: float = -1.0
    min_area: int = 200
    max_area: int | None = None
    morph_kernel_size: int = 3
    morph_iterations: int = 1
    warmup_frames: int = 0
    connectivity: int = 8

    def __post_init__(self) -> None:
        if isinstance(self.history, bool) or int(self.history) < 1:
            raise MotionError("history doit être un entier supérieur ou égal à 1.")
        if isinstance(self.var_threshold, bool) or float(self.var_threshold) <= 0:
            raise MotionError("var_threshold doit être strictement positif.")
        if not isinstance(self.detect_shadows, bool):
            raise MotionError("detect_shadows doit être un booléen.")
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, Real):
            raise MotionError("learning_rate doit être un nombre réel.")
        if not (-1.0 <= float(self.learning_rate) <= 1.0):
            raise MotionError("learning_rate doit être compris entre -1 et 1.")
        if isinstance(self.min_area, bool) or int(self.min_area) < 1:
            raise MotionError("min_area doit être un entier supérieur ou égal à 1.")
        if self.max_area is not None and int(self.max_area) <= int(self.min_area):
            raise MotionError("max_area doit être supérieur à min_area.")
        if int(self.morph_kernel_size) < 1 or int(self.morph_kernel_size) % 2 == 0:
            raise MotionError("morph_kernel_size doit être un entier impair >= 1.")
        if int(self.morph_iterations) < 0:
            raise MotionError("morph_iterations doit être positif ou nul.")
        if isinstance(self.warmup_frames, bool) or int(self.warmup_frames) < 0:
            raise MotionError("warmup_frames doit être un entier positif ou nul.")
        if int(self.connectivity) not in (4, 8):
            raise MotionError("connectivity doit valoir 4 ou 8.")

    def to_dict(self) -> dict[str, object]:
        return {
            "history": int(self.history),
            "var_threshold": float(self.var_threshold),
            "detect_shadows": self.detect_shadows,
            "learning_rate": float(self.learning_rate),
            "min_area": int(self.min_area),
            "max_area": None if self.max_area is None else int(self.max_area),
            "morph_kernel_size": int(self.morph_kernel_size),
            "morph_iterations": int(self.morph_iterations),
            "warmup_frames": int(self.warmup_frames),
            "connectivity": int(self.connectivity),
        }


@dataclass(frozen=True)
class MotionComponent:
    """Une composante de premier plan filtrée."""

    x: int
    y: int
    width: int
    height: int
    area: int
    centroid_x: float
    centroid_y: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height

    @property
    def centroid(self) -> tuple[float, float]:
        return self.centroid_x, self.centroid_y


@dataclass(frozen=True)
class MotionResult:
    """Masque de mouvement, composantes et indicateurs de la frame."""

    foreground_mask: np.ndarray
    components: tuple[MotionComponent, ...]
    frame_index: int
    frame_area: int

    @property
    def motion_area(self) -> int:
        return sum(component.area for component in self.components)

    @property
    def motion_ratio(self) -> float:
        if self.frame_area <= 0:
            return 0.0
        return float(self.motion_area) / float(self.frame_area)

    @property
    def is_motion(self) -> bool:
        return bool(self.components)

    def draw(self, image: np.ndarray, *, color: tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
        """Dessine les boîtes et centroïdes sur une copie de l'image."""

        if not isinstance(image, np.ndarray):
            raise MotionError("image doit être un numpy.ndarray.")
        if image.ndim not in (2, 3):
            raise MotionError("image doit être 2D ou 3D.")
        canvas = image.copy()
        for component in self.components:
            x, y, width, height = component.bbox
            cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), color, 2)
            center = (int(round(component.centroid_x)), int(round(component.centroid_y)))
            cv2.circle(canvas, center, 3, color, -1)
        return canvas


@dataclass
class _Track:
    track_id: int
    centroid_x: float
    centroid_y: float
    side: int
    missing_updates: int = 0


@dataclass(frozen=True)
class MotionCounterConfig:
    """Ligne virtuelle et association des centroïdes entre deux frames."""

    line_start: tuple[float, float]
    line_end: tuple[float, float]
    max_match_distance: float = 80.0
    max_missing_updates: int = 5
    min_displacement: float = 2.0

    def __post_init__(self) -> None:
        for name in ("line_start", "line_end"):
            point = getattr(self, name)
            if (
                not isinstance(point, (tuple, list))
                or len(point) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) for v in point)
            ):
                raise MotionError(f"{name} doit être une paire de nombres.")
        start = (float(self.line_start[0]), float(self.line_start[1]))
        end = (float(self.line_end[0]), float(self.line_end[1]))
        if start == end:
            raise MotionError("Les extrémités de la ligne doivent être distinctes.")
        if float(self.max_match_distance) <= 0:
            raise MotionError("max_match_distance doit être strictement positif.")
        if isinstance(self.max_missing_updates, bool) or int(self.max_missing_updates) < 0:
            raise MotionError("max_missing_updates doit être positif ou nul.")
        if float(self.min_displacement) < 0:
            raise MotionError("min_displacement doit être positif ou nul.")


@dataclass(frozen=True)
class Crossing:
    """Franchissement de la ligne virtuelle par une piste."""

    track_id: int
    direction: str
    from_side: int
    to_side: int
    centroid_x: float
    centroid_y: float
    frame_index: int


def _line_side(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    epsilon: float = 1e-6,
) -> int:
    x, y = point
    x1, y1 = start
    x2, y2 = end
    value = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


class MotionDetector:
    """Détecteur MOG2 avec composantes filtrées."""

    def __init__(self, config: MotionConfig | None = None) -> None:
        if config is not None and not isinstance(config, MotionConfig):
            raise MotionError("config doit être une MotionConfig.")
        self._config = config or MotionConfig()
        self._subtractor = self._create_subtractor()
        self._frame_index = 0

    @property
    def config(self) -> MotionConfig:
        return self._config

    def _create_subtractor(self) -> cv2.BackgroundSubtractor:
        return cv2.createBackgroundSubtractorMOG2(
            history=int(self._config.history),
            varThreshold=float(self._config.var_threshold),
            detectShadows=bool(self._config.detect_shadows),
        )

    def reset(self) -> None:
        """Réinitialise le fond appris et l'index de frame."""

        self._subtractor = self._create_subtractor()
        self._frame_index = 0

    @property
    def background(self) -> np.ndarray | None:
        """Image de fond apprise, ou ``None`` avant la première frame."""

        image = self._subtractor.getBackgroundImage()
        return None if image is None else image.copy()

    def detect(self, frame_gray: np.ndarray) -> MotionResult:
        if not isinstance(frame_gray, np.ndarray):
            raise MotionError(
                f"frame_gray doit être un numpy.ndarray, reçu {type(frame_gray).__name__}."
            )
        if frame_gray.dtype != np.uint8:
            raise MotionError(f"frame_gray doit être de type uint8 (reçu {frame_gray.dtype}).")
        if frame_gray.ndim != 2:
            raise MotionError(
                f"frame_gray doit être une image 2D en niveaux de gris "
                f"(forme reçue : {frame_gray.shape})."
            )

        raw_mask = self._subtractor.apply(
            frame_gray,
            learningRate=float(self._config.learning_rate),
        )
        mask = raw_mask.copy()
        if self._config.detect_shadows:
            # MOG2 marque les ombres à 127 ; seule la valeur 255 est du mouvement.
            mask[raw_mask != 255] = 0

        kernel_size = int(self._config.morph_kernel_size)
        if kernel_size > 1 and int(self._config.morph_iterations) > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size),
            )
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel,
                iterations=int(self._config.morph_iterations),
            )
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=int(self._config.morph_iterations),
            )

        self._frame_index += 1
        components: tuple[MotionComponent, ...] = ()
        if self._frame_index > int(self._config.warmup_frames):
            components = self._components(mask)

        return MotionResult(
            foreground_mask=mask,
            components=components,
            frame_index=self._frame_index - 1,
            frame_area=int(frame_gray.shape[0] * frame_gray.shape[1]),
        )

    def _components(self, mask: np.ndarray) -> tuple[MotionComponent, ...]:
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask,
            connectivity=int(self._config.connectivity),
        )
        found: list[MotionComponent] = []
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < int(self._config.min_area):
                continue
            if self._config.max_area is not None and area > int(self._config.max_area):
                continue
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            centroid_x, centroid_y = centroids[label]
            found.append(
                MotionComponent(
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    area=area,
                    centroid_x=float(centroid_x),
                    centroid_y=float(centroid_y),
                )
            )
        found.sort(key=lambda component: component.area, reverse=True)
        return tuple(found)


class MotionCounter:
    """Compteur de franchissements basé sur un suivi nearest-neighbor simple.

    Le sens ``forward`` correspond à un passage du côté négatif vers le côté
    positif de la ligne orientée ``line_start -> line_end``. Cette convention est
    explicite pour éviter d'inventer une sémantique « entrée / sortie » sans
    orientation de caméra documentée.
    """

    def __init__(self, config: MotionCounterConfig) -> None:
        if not isinstance(config, MotionCounterConfig):
            raise MotionError("config doit être une MotionCounterConfig.")
        self._config = config
        self._start = (float(config.line_start[0]), float(config.line_start[1]))
        self._end = (float(config.line_end[0]), float(config.line_end[1]))
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self.forward_count = 0
        self.backward_count = 0

    @property
    def active_tracks(self) -> int:
        return len(self._tracks)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1
        self.forward_count = 0
        self.backward_count = 0

    def update(
        self,
        components: tuple[MotionComponent, ...] | list[MotionComponent],
        *,
        frame_index: int = -1,
    ) -> tuple[Crossing, ...]:
        candidates = list(components)
        for component in candidates:
            if not isinstance(component, MotionComponent):
                raise MotionError(
                    "Chaque composante doit être une MotionComponent, "
                    f"reçu {type(component).__name__}."
                )

        unmatched_components = set(range(len(candidates)))
        unmatched_tracks = set(self._tracks)
        matches: list[tuple[int, int]] = []

        # Association gloutonne par distance croissante.
        pairs: list[tuple[float, int, int]] = []
        for track_id in unmatched_tracks:
            track = self._tracks[track_id]
            for index in unmatched_components:
                component = candidates[index]
                distance_squared = (
                    (component.centroid_x - track.centroid_x) ** 2
                    + (component.centroid_y - track.centroid_y) ** 2
                )
                if distance_squared <= float(self._config.max_match_distance) ** 2:
                    pairs.append((distance_squared, track_id, index))
        pairs.sort(key=lambda item: item[0])
        used_tracks: set[int] = set()
        used_components: set[int] = set()
        for _, track_id, index in pairs:
            if track_id in used_tracks or index in used_components:
                continue
            used_tracks.add(track_id)
            used_components.add(index)
            matches.append((track_id, index))

        crossings: list[Crossing] = []
        matched_components: set[int] = set()
        matched_tracks: set[int] = set()
        for track_id, index in matches:
            track = self._tracks[track_id]
            component = candidates[index]
            new_side = _line_side(
                component.centroid,
                self._start,
                self._end,
            )
            displacement = (
                (component.centroid_x - track.centroid_x) ** 2
                + (component.centroid_y - track.centroid_y) ** 2
            ) ** 0.5
            if (
                track.side != 0
                and new_side != 0
                and new_side != track.side
                and displacement >= float(self._config.min_displacement)
            ):
                direction = "forward" if track.side < 0 < new_side else "backward"
                if direction == "forward":
                    self.forward_count += 1
                else:
                    self.backward_count += 1
                crossings.append(
                    Crossing(
                        track_id=track_id,
                        direction=direction,
                        from_side=track.side,
                        to_side=new_side,
                        centroid_x=component.centroid_x,
                        centroid_y=component.centroid_y,
                        frame_index=frame_index,
                    )
                )
            track.centroid_x = component.centroid_x
            track.centroid_y = component.centroid_y
            track.side = new_side
            track.missing_updates = 0
            matched_components.add(index)
            matched_tracks.add(track_id)

        # Pistes non appariées : on tolère quelques frames manquantes.
        for track_id in list(self._tracks):
            if track_id in matched_tracks:
                continue
            track = self._tracks[track_id]
            track.missing_updates += 1
            if track.missing_updates > int(self._config.max_missing_updates):
                del self._tracks[track_id]

        # Nouvelles pistes pour les composantes non appariées.
        for index in sorted(unmatched_components - matched_components):
            component = candidates[index]
            self._tracks[self._next_track_id] = _Track(
                track_id=self._next_track_id,
                centroid_x=component.centroid_x,
                centroid_y=component.centroid_y,
                side=_line_side(component.centroid, self._start, self._end),
            )
            self._next_track_id += 1

        return tuple(crossings)
