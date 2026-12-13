"""Sources de données du dashboard et contrat d'intégration avec M1/M2/M3.

Le mode « démonstration » lit des fichiers locaux explicitement signalés comme
tels. Le mode « intégration » attend un objet conforme au protocole
:class:`SnapshotProvider`, que le binôme pourra brancher sur M1 (acquisition),
M2 (polygones) et M3 (prétraitement) sans modifier M4.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np

from smart_parking.common.geometry import PolygonError, image_size_from_shape, validate_polygon
from smart_parking.common.models import Space
from smart_parking.detection.validation import DetectionInputError, validate_frame_and_reference


class DataSourceError(ValueError):
    """Fichier, image ou configuration de démonstration invalide."""


class LiveIntegrationUnavailable(RuntimeError):
    """M1/M2/M3 ne sont pas encore branchés au dashboard."""


@dataclass(frozen=True)
class SpaceConfig:
    """Places lues depuis le format JSON de M2 (adaptateur de lecture)."""

    spaces: tuple[Space, ...]
    image_size: tuple[int, int] | None = None
    camera_id: str | None = None
    note: str | None = None
    source_path: Path | None = None


@dataclass(frozen=True)
class ParkingSnapshot:
    """Une frame, sa référence vide et les places à analyser."""

    frame_gray: np.ndarray
    reference_gray: np.ndarray
    spaces: tuple[Space, ...]
    polygon_reference_size: tuple[int, int] | None = None
    source_label: str = "source inconnue"
    is_demo: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SnapshotProvider(Protocol):
    """Interface d'intégration M1/M2/M3 -> dashboard.

    L'implémentation doit fournir une frame déjà prétraitée en gris (M3), une
    référence vide compatible et les polygones de M2. Elle ne doit pas
    contourner M4 pour décider de l'occupation.
    """

    def load_snapshot(self) -> ParkingSnapshot:
        """Retourne un snapshot cohérent ou lève une erreur explicite."""


def _read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise DataSourceError(f"Fichier JSON introuvable : {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataSourceError(f"JSON illisible : {path} ({exc})") from exc
    if not isinstance(payload, dict):
        raise DataSourceError("Le fichier JSON doit contenir un objet.")
    return payload


def parse_space_config(payload: Mapping[str, Any], *, source_path: Path | None = None) -> SpaceConfig:
    """Valide le format M2 sans réimplémenter la sélection interactive."""

    raw_spaces = payload.get("spaces")
    if not isinstance(raw_spaces, list) or not raw_spaces:
        raise DataSourceError("La configuration doit contenir une liste 'spaces' non vide.")

    image_size: tuple[int, int] | None = None
    width = payload.get("image_width")
    height = payload.get("image_height")
    if width is not None or height is not None:
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise DataSourceError("image_width et image_height doivent être deux entiers positifs.")
        image_size = (width, height)

    spaces: list[Space] = []
    seen: set[str] = set()
    for index, raw_space in enumerate(raw_spaces):
        if not isinstance(raw_space, dict):
            raise DataSourceError(f"spaces[{index}] doit être un objet.")
        space_id = raw_space.get("id")
        if not isinstance(space_id, str) or not space_id.strip():
            raise DataSourceError(f"spaces[{index}].id doit être une chaîne non vide.")
        if space_id in seen:
            raise DataSourceError(f"Identifiant de place dupliqué : {space_id}")
        seen.add(space_id)
        available = raw_space.get("available", True)
        if not isinstance(available, bool):
            raise DataSourceError(f"Place '{space_id}' : available doit être un booléen.")
        try:
            if image_size is not None:
                polygon = validate_polygon(
                    raw_space.get("polygon"),
                    (image_size[1], image_size[0]),
                    min_area=1.0,
                )
            else:
                polygon = validate_polygon(raw_space.get("polygon"), None, min_area=1.0)
        except PolygonError as exc:
            raise DataSourceError(f"Place '{space_id}' : {exc}") from exc
        spaces.append(Space(space_id, polygon, available))

    camera_id = payload.get("camera_id")
    if camera_id is not None and not isinstance(camera_id, str):
        raise DataSourceError("camera_id doit être une chaîne.")
    note = payload.get("_note")
    if note is not None and not isinstance(note, str):
        raise DataSourceError("_note doit être une chaîne.")
    return SpaceConfig(
        spaces=tuple(spaces),
        image_size=image_size,
        camera_id=camera_id,
        note=note,
        source_path=source_path,
    )


def load_spaces_config(path: str | Path) -> SpaceConfig:
    """Charge un fichier de places au format du contrat M2."""

    config_path = Path(path).expanduser()
    payload = _read_json(config_path)
    return parse_space_config(payload, source_path=config_path)


def load_grayscale_image(path: str | Path) -> np.ndarray:
    """Charge une image en niveaux de gris, sans redimensionnement implicite."""

    image_path = Path(path).expanduser()
    if not image_path.is_file():
        raise DataSourceError(f"Image introuvable : {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise DataSourceError(f"Image illisible : {image_path}")
    return image


def load_bgr_image(path: str | Path) -> np.ndarray:
    """Charge une image couleur BGR (affichage dashboard)."""

    image_path = Path(path).expanduser()
    if not image_path.is_file():
        raise DataSourceError(f"Image introuvable : {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise DataSourceError(f"Image illisible : {image_path}")
    return image


def decode_uploaded_image(data: bytes, *, grayscale: bool = True) -> np.ndarray:
    """Décode un upload Streamlit en image OpenCV."""

    if not isinstance(data, (bytes, bytearray)) or not data:
        raise DataSourceError("Fichier image vide.")
    buffer = np.frombuffer(data, dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(buffer, flag)
    if image is None:
        raise DataSourceError("Format d'image non reconnu ou fichier corrompu.")
    return image


def decode_uploaded_json(data: bytes) -> Mapping[str, Any]:
    """Décode un upload JSON Streamlit."""

    try:
        text = data.decode("utf-8-sig")
        payload = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataSourceError(f"JSON invalide : {exc}") from exc
    if not isinstance(payload, dict):
        raise DataSourceError("Le JSON doit contenir un objet.")
    return payload


def build_snapshot(
    frame_gray: np.ndarray,
    reference_gray: np.ndarray,
    space_config: SpaceConfig,
    *,
    source_label: str,
    is_demo: bool,
    metadata: Mapping[str, Any] | None = None,
    polygon_reference_size: tuple[int, int] | None = None,
) -> ParkingSnapshot:
    """Vérifie la compatibilité frame/référence et construit un snapshot."""

    try:
        frame, reference = validate_frame_and_reference(frame_gray, reference_gray)
    except DetectionInputError as exc:
        raise DataSourceError(str(exc)) from exc

    size = polygon_reference_size
    if size is None and space_config.image_size is not None:
        size = space_config.image_size
    if size is not None:
        try:
            frame_size = image_size_from_shape(frame.shape)
        except PolygonError as exc:
            raise DataSourceError(str(exc)) from exc
        if size != frame_size:
            # La mise à l'échelle reste explicite et sera appliquée par M4.
            metadata = dict(metadata or {})
            metadata.setdefault("polygon_scale", f"{size[0]}x{size[1]} -> {frame_size[0]}x{frame_size[1]}")

    return ParkingSnapshot(
        frame_gray=frame,
        reference_gray=reference,
        spaces=space_config.spaces,
        polygon_reference_size=size,
        source_label=source_label,
        is_demo=is_demo,
        metadata=dict(metadata or {}),
    )


def get_demo_paths(root: str | Path) -> dict[str, Path]:
    """Chemins de démonstration par défaut (fichiers d'expérimentation)."""

    base = Path(root)
    return {
        "config": base / "config" / "parking_spaces.demo.json",
        "reference": base / "data" / "outputs" / "reference_vide.png",
        "frame": base / "data" / "outputs" / "seule_rouge_occupee.png",
    }


def load_demo_snapshot(
    root: str | Path,
    *,
    config_path: str | Path | None = None,
    frame_path: str | Path | None = None,
    reference_path: str | Path | None = None,
) -> ParkingSnapshot:
    """Charge la démonstration locale explicitement identifiée.

    Les fichiers par défaut proviennent des expérimentations du dépôt. Ils ne
    représentent pas une validation sur un parking réel ni le flux M1 final.
    """

    defaults = get_demo_paths(root)
    config_file = Path(config_path).expanduser() if config_path else defaults["config"]
    frame_file = Path(frame_path).expanduser() if frame_path else defaults["frame"]
    reference_file = (
        Path(reference_path).expanduser() if reference_path else defaults["reference"]
    )

    missing = [str(path) for path in (config_file, frame_file, reference_file) if not path.is_file()]
    if missing:
        raise DataSourceError(
            "Fichiers de démonstration absents : " + ", ".join(missing)
        )

    space_config = load_spaces_config(config_file)
    frame = load_grayscale_image(frame_file)
    reference = load_grayscale_image(reference_file)
    return build_snapshot(
        frame,
        reference,
        space_config,
        source_label="Démonstration locale — fichiers d'expérimentation (pas M1/M3 final)",
        is_demo=True,
        metadata={
            "config": str(config_file),
            "frame": str(frame_file),
            "reference": str(reference_file),
        },
    )


def discover_demo_frames(root: str | Path) -> list[dict[str, str]]:
    """Liste les images de démonstration compatibles avec la référence.

    Une image de dimension différente est volontairement exclue : aucune
    redimensionnement implicite n'est effectué.
    """

    defaults = get_demo_paths(root)
    reference_path = defaults["reference"]
    if not reference_path.is_file():
        return []
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        return []
    candidates = [
        ("Une place occupée", Path(root) / "data" / "outputs" / "seule_rouge_occupee.png"),
        ("Deux places occupées", Path(root) / "data" / "outputs" / "places_occupees.png"),
        ("Référence vide", defaults["reference"]),
    ]
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for label, path in candidates:
        key = str(path)
        if key in seen or not path.is_file():
            continue
        image = cv2.imread(key, cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != reference.shape:
            continue
        seen.add(key)
        result.append({"label": label, "path": key})
    return result
