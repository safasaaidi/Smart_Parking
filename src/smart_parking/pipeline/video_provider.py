"""Adaptateur M1/M2/M3 -> dashboard.

``VideoSnapshotProvider`` relie les modules d'acquisition (M1), de configuration
(M2) et de prétraitement (M3) au contrat ``SnapshotProvider`` du dashboard. Il
peut appliquer M7 (ombres) avant M3 lorsqu'une référence couleur est disponible.

Le fournisseur ouvre la source à chaque appel, lit une frame et la libère. Pour
un flux caméra continu, un adaptateur spécifique peut conserver la capture
ouverte ; ce module privilégie la simplicité et la reproductibilité.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2

from smart_parking.acquisition import VideoSource
from smart_parking.configuration import ParkingSpacesConfig, load_spaces_config
from smart_parking.dashboard.sources import (
    DataSourceError,
    ParkingSnapshot,
    SpaceConfig,
    build_snapshot,
)
from smart_parking.preprocessing import ImagePreprocessor, PreprocessConfig
from smart_parking.shadows import ShadowConfig, remove_shadows

__all__ = ["PipelineError", "VideoSnapshotProvider"]


class PipelineError(RuntimeError):
    """Configuration incohérente ou frame impossible à lire."""


class VideoSnapshotProvider:
    """Fournit au dashboard une frame M1 prétraitée par M3.

    Paramètres
    ----------
    source:
        Index de caméra ou chemin de fichier vidéo.
    config_path:
        Fichier JSON de places (M2).
    reference_path:
        Image de référence vide couleur. Exclusive avec ``reference_frame_index``.
    reference_frame_index:
        Index de la frame vide dans la vidéo. Exige un fichier vidéo.
    frame_index:
        Index de la frame à analyser (ignoré si ``frame_timestamp_ms`` est fourni).
    frame_timestamp_ms:
        Position en millisecondes de la frame à analyser.
    preprocess_config:
        Paramètres M3. Les mêmes sont appliqués à la frame et à la référence.
    shadow_config:
        Si fourni, M7 supprime les ombres avant M3. La référence doit être en
        couleur, ce qui est le cas d'une image chargée en BGR ou d'une frame
        vidéo.
    """

    def __init__(
        self,
        source: str | Path | int,
        config_path: str | Path,
        *,
        reference_path: str | Path | None = None,
        reference_frame_index: int | None = None,
        frame_index: int = 0,
        frame_timestamp_ms: float | None = None,
        preprocess_config: PreprocessConfig | None = None,
        shadow_config: ShadowConfig | None = None,
    ) -> None:
        if reference_path is not None and reference_frame_index is not None:
            raise PipelineError(
                "Fournissez reference_path OU reference_frame_index, pas les deux."
            )
        if reference_path is None and reference_frame_index is None:
            raise PipelineError(
                "Une référence vide est obligatoire : fournissez reference_path "
                "ou reference_frame_index."
            )
        if reference_path is not None and not Path(reference_path).expanduser().is_file():
            raise PipelineError(f"Image de référence introuvable : {reference_path}")
        if preprocess_config is not None and not isinstance(
            preprocess_config, PreprocessConfig
        ):
            raise PipelineError("preprocess_config doit être une PreprocessConfig.")
        if shadow_config is not None and not isinstance(shadow_config, ShadowConfig):
            raise PipelineError("shadow_config doit être une ShadowConfig.")

        self._source = source
        self._config_path = Path(config_path).expanduser()
        self._reference_path = (
            None if reference_path is None else Path(reference_path).expanduser()
        )
        self._reference_frame_index = reference_frame_index
        self._frame_index = int(frame_index)
        self._frame_timestamp_ms = (
            None if frame_timestamp_ms is None else float(frame_timestamp_ms)
        )
        self._preprocessor = ImagePreprocessor(preprocess_config)
        self._shadow_config = shadow_config

        if not self._config_path.is_file():
            raise PipelineError(f"Configuration M2 introuvable : {self._config_path}")

    def _load_config(self) -> ParkingSpacesConfig:
        try:
            return load_spaces_config(self._config_path)
        except Exception as exc:  # noqa: BLE001 - message d'intégration explicite
            raise PipelineError(f"Configuration M2 invalide : {exc}") from exc

    def _read_reference(self, video: VideoSource):  # noqa: ANN202
        if self._reference_path is not None:
            reference_bgr = cv2.imread(str(self._reference_path), cv2.IMREAD_COLOR)
            if reference_bgr is None:
                raise PipelineError(
                    f"Image de référence illisible : {self._reference_path}"
                )
            return reference_bgr, {"reference": str(self._reference_path)}

        assert self._reference_frame_index is not None
        if isinstance(self._source, int):
            raise PipelineError(
                "reference_frame_index est réservé aux fichiers vidéo ; "
                "utilisez reference_path pour une caméra."
            )
        video.seek_frame(self._reference_frame_index)
        frame = video.read()
        if frame is None:
            raise PipelineError(
                "Impossible de lire la frame de référence "
                f"{self._reference_frame_index} dans {video.source_label}."
            )
        return frame.image, {"reference_frame_index": self._reference_frame_index}

    def load_snapshot(self) -> ParkingSnapshot:
        """Lit une frame, applique M7/M3 et retourne un :class:`ParkingSnapshot`."""

        config = self._load_config()
        if self._frame_index < 0:
            raise PipelineError("frame_index doit être positif ou nul.")

        try:
            video = VideoSource(self._source)
        except Exception as exc:  # noqa: BLE001 - erreur d'acquisition
            raise PipelineError(f"Source M1 invalide : {exc}") from exc

        try:
            with video:
                reference_bgr, reference_metadata = self._read_reference(video)
                if self._frame_timestamp_ms is not None:
                    video.seek_ms(self._frame_timestamp_ms)
                else:
                    video.seek_frame(self._frame_index)
                frame = video.read()
                if frame is None:
                    raise PipelineError(
                        "Impossible de lire la frame demandée dans "
                        f"{video.source_label}."
                    )
                info = video.info()
        except PipelineError:
            raise
        except Exception as exc:  # noqa: BLE001 - erreur OpenCV ou de décodage
            raise PipelineError(f"Lecture M1 impossible : {exc}") from exc

        if frame.image.shape[:2] != reference_bgr.shape[:2]:
            raise PipelineError(
                "La frame et la référence ont des dimensions différentes : "
                f"{frame.image.shape[:2]} vs {reference_bgr.shape[:2]}. "
                "Aucun redimensionnement implicite n'est effectué."
            )

        metadata: dict[str, Any] = {
            "video_source": video.source_label,
            "frame_index": int(frame.index),
            "source_width": int(info.width),
            "source_height": int(info.height),
            "source_fps": float(info.fps),
            "preprocess": self._preprocessor.config.to_dict(),
            **reference_metadata,
        }
        if frame.timestamp_ms is not None:
            metadata["frame_timestamp_ms"] = float(frame.timestamp_ms)

        frame_bgr = frame.image
        if self._shadow_config is not None:
            shadow_result = remove_shadows(
                frame_bgr,
                reference_bgr,
                self._shadow_config,
            )
            frame_bgr = shadow_result.image
            metadata["shadow_removal"] = {
                "config": self._shadow_config.to_dict(),
                "shadow_ratio": shadow_result.shadow_ratio,
            }

        frame_gray, reference_gray = self._preprocessor.process_pair(
            frame_bgr,
            reference_bgr,
        )

        space_config = SpaceConfig(
            spaces=config.spaces,
            image_size=config.image_size,
            camera_id=config.camera_id,
            note=config.note,
            source_path=config.source_path,
        )
        try:
            return build_snapshot(
                frame_gray,
                reference_gray,
                space_config,
                source_label=(
                    f"M1/M3 — {video.source_label} (frame {frame.index})"
                ),
                is_demo=False,
                metadata=metadata,
            )
        except DataSourceError as exc:
            raise PipelineError(str(exc)) from exc
