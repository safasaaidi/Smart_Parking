"""M1 — acquisition de frames depuis une vidéo ou une caméra.

Le module encapsule ``cv2.VideoCapture`` derrière une petite classe testable :
ouverture explicite, lecture séquentielle, saut vers une frame ou un instant,
itération bornée et libération garantie.

Aucun chemin de production n'est codé en dur : la source est toujours fournie
par l'appelant (index de caméra ou chemin de fichier vidéo).

Exemple ::

    with VideoSource("data/raw/parking_mouvements.mp4") as source:
        frame = source.read()
        if frame is not None:
            print(frame.index, frame.image.shape)
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

__all__ = [
    "AcquisitionError",
    "Frame",
    "VideoSource",
    "VideoSourceInfo",
]


class AcquisitionError(RuntimeError):
    """Source vidéo absente, illisible ou paramètre d'acquisition invalide."""


@dataclass(frozen=True)
class Frame:
    """Une frame lue, avec son index et son horodatage dans la source."""

    image: np.ndarray
    index: int
    timestamp_ms: float | None
    source: str

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass(frozen=True)
class VideoSourceInfo:
    """Métadonnées lues sur la source, sans garantie de précision du codec."""

    source: str
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float | None:
        if self.fps <= 0 or self.frame_count <= 0:
            return None
        return self.frame_count / self.fps


def _normalize_source(source: str | Path | int) -> str | int:
    if isinstance(source, bool):
        raise AcquisitionError("La source ne peut pas être un booléen.")
    if isinstance(source, Integral):
        index = int(source)
        if index < 0:
            raise AcquisitionError("L'index de caméra doit être positif ou nul.")
        return index
    if isinstance(source, (str, Path)):
        text = str(source).strip()
        if not text:
            raise AcquisitionError("La source vidéo est vide.")
        candidate = Path(text).expanduser()
        if candidate.exists() or candidate.suffix:
            # Un chemin de fichier doit exister ; un index de caméra reste un int.
            if not candidate.is_file():
                raise AcquisitionError(f"Fichier vidéo introuvable : {candidate}")
            return str(candidate)
        # Une chaîne sans suffixe peut être une URL de flux ; on la laisse à OpenCV.
        return text
    raise AcquisitionError(
        f"Source non supportée : {type(source).__name__}. "
        "Utilisez un chemin de fichier ou un index de caméra entier."
    )


class VideoSource:
    """Lecteur de frames OpenCV avec gestion explicite du cycle de vie."""

    def __init__(
        self,
        source: str | Path | int,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> None:
        self._source_raw = _normalize_source(source)
        self._source_label = str(self._source_raw)
        for name, value in (("width", width), ("height", height)):
            if value is not None and (isinstance(value, bool) or int(value) <= 0):
                raise AcquisitionError(f"{name} doit être un entier strictement positif.")
        if fps is not None and (isinstance(fps, bool) or float(fps) <= 0):
            raise AcquisitionError("fps doit être strictement positif.")
        self._requested_width = None if width is None else int(width)
        self._requested_height = None if height is None else int(height)
        self._requested_fps = None if fps is None else float(fps)
        self._capture: cv2.VideoCapture | None = None
        self._next_index = 0

    # ------------------------------------------------------------------
    # Cycle de vie
    # ------------------------------------------------------------------
    @property
    def source_label(self) -> str:
        return self._source_label

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    @property
    def next_index(self) -> int:
        """Index de la prochaine frame lue séquentiellement."""

        return self._next_index

    def open(self) -> "VideoSource":
        if self.is_open:
            return self
        capture = cv2.VideoCapture(self._source_raw)
        if not capture.isOpened():
            capture.release()
            raise AcquisitionError(f"Impossible d'ouvrir la source vidéo : {self._source_label}")
        if self._requested_width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._requested_width)
        if self._requested_height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._requested_height)
        if self._requested_fps is not None:
            capture.set(cv2.CAP_PROP_FPS, self._requested_fps)
        self._capture = capture
        self._next_index = 0
        return self

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback) -> None:  # noqa: ANN001
        self.release()

    def __del__(self) -> None:  # pragma: no cover - sécurité de libération
        try:
            self.release()
        except Exception:  # noqa: BLE001 - un destructeur ne doit jamais lever
            pass

    # ------------------------------------------------------------------
    # Lecture
    # ------------------------------------------------------------------
    def info(self) -> VideoSourceInfo:
        capture = self._require_capture()
        return VideoSourceInfo(
            source=self._source_label,
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            frame_count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )

    def read(self) -> Frame | None:
        """Lit la frame suivante, ou ``None`` en fin de flux ou en cas d'échec.

        OpenCV ne distingue pas toujours une fin de fichier d'une frame
        corrompue sans inspecter le codec. Le contrat reste donc simple : ``None``
        signifie « aucune frame disponible ».
        """

        capture = self._require_capture()
        ok, image = capture.read()
        if not ok or image is None:
            return None
        index = self._next_index
        self._next_index += 1
        timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        return Frame(
            image=image,
            index=index,
            timestamp_ms=timestamp_ms if timestamp_ms > 0 else None,
            source=self._source_label,
        )

    def frames(
        self,
        *,
        max_frames: int | None = None,
        stride: int = 1,
    ) -> Iterator[Frame]:
        """Itère sur les frames, avec limite et pas optionnels.

        ``stride=2`` lit et ignore une frame sur deux. ``max_frames`` compte les
        frames **retournées**, pas les frames lues.
        """

        if max_frames is not None and (isinstance(max_frames, bool) or int(max_frames) < 0):
            raise AcquisitionError("max_frames doit être un entier positif ou nul.")
        if isinstance(stride, bool) or int(stride) < 1:
            raise AcquisitionError("stride doit être un entier supérieur ou égal à 1.")
        yielded = 0
        while max_frames is None or yielded < int(max_frames):
            frame = self.read()
            if frame is None:
                return
            if frame.index % int(stride) == 0:
                yielded += 1
                yield frame

    def seek_frame(self, index: int) -> None:
        """Positionne la lecture sur une frame.

        Le codec peut arrondir la position ; l'index retourné par :meth:`read`
        reste l'index logique suivant, pas nécessairement l'index demandé.
        """

        if isinstance(index, bool) or not isinstance(index, Integral) or int(index) < 0:
            raise AcquisitionError("L'index de frame doit être un entier positif ou nul.")
        capture = self._require_capture()
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
            raise AcquisitionError(f"Impossible de se positionner sur la frame {index}.")
        self._next_index = int(index)

    def seek_ms(self, timestamp_ms: float) -> None:
        if isinstance(timestamp_ms, bool) or float(timestamp_ms) < 0:
            raise AcquisitionError("L'horodatage doit être positif ou nul.")
        capture = self._require_capture()
        if not capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp_ms)):
            raise AcquisitionError(
                f"Impossible de se positionner à {float(timestamp_ms):.0f} ms."
            )
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps > 0:
            self._next_index = int(round(float(timestamp_ms) * fps / 1000.0))
        else:
            # L'index exact n'est pas garanti par le codec ; on repart de zéro.
            self._next_index = 0

    def _require_capture(self) -> cv2.VideoCapture:
        if not self.is_open:
            raise AcquisitionError("La source vidéo n'est pas ouverte. Appelez open().")
        assert self._capture is not None
        return self._capture

    def read_bgr(self) -> Frame | None:
        """Alias explicite : les frames OpenCV sont en BGR 3 canaux."""

        return self.read()
