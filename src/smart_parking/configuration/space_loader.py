"""M2 — chargement, validation et sauvegarde de la configuration des places.

Le format JSON est décrit dans ``docs/data_contract.md``. Le module est le point
d'entrée commun pour le dashboard, le détecteur et les outils de sélection de
polygones. Il ne dessine pas de polygones et ne fait aucune acquisition vidéo.

Exemple de fichier :

    {
      "camera_id": "camera_01",
      "image_width": 1712,
      "image_height": 918,
      "spaces": [
        {"id": "P01", "polygon": [[100, 100], [200, 100], [200, 220], [100, 220]]}
      ],
      "_note": "Calibré le ..."
    }
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from smart_parking.common.geometry import PolygonError, validate_polygon
from smart_parking.common.models import Space


class ConfigurationError(ValueError):
    """Configuration de places absente, illisible ou invalide."""


@dataclass(frozen=True)
class ParkingSpacesConfig:
    """Configuration validée d'une caméra et de ses places."""

    spaces: tuple[Space, ...]
    image_size: tuple[int, int] | None = None
    camera_id: str | None = None
    note: str | None = None
    source_path: Path | None = None

    @property
    def width(self) -> int | None:
        return None if self.image_size is None else self.image_size[0]

    @property
    def height(self) -> int | None:
        return None if self.image_size is None else self.image_size[1]

    @property
    def space_ids(self) -> tuple[str, ...]:
        return tuple(space.space_id for space in self.spaces)

    def to_contract_dict(self) -> dict[str, Any]:
        """Sérialise la configuration au format JSON du contrat."""

        payload: dict[str, Any] = {
            "spaces": [space.to_contract_dict() for space in self.spaces],
        }
        if self.camera_id is not None:
            payload["camera_id"] = self.camera_id
        if self.image_size is not None:
            payload["image_width"], payload["image_height"] = self.image_size
        if self.note is not None:
            payload["_note"] = self.note
        return payload


def _read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"Fichier de configuration introuvable : {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Fichier de configuration illisible : {path} ({exc})") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError("La configuration doit être un objet JSON.")
    return payload


def _read_image_size(payload: Mapping[str, Any]) -> tuple[int, int] | None:
    width = payload.get("image_width")
    height = payload.get("image_height")
    if width is None and height is None:
        return None
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ConfigurationError(
            "image_width et image_height doivent être deux entiers positifs "
            "fournis ensemble."
        )
    return width, height


def _parse_available(raw_space: Mapping[str, Any], space_id: str) -> bool:
    available = raw_space.get("available", True)
    if not isinstance(available, bool):
        raise ConfigurationError(
            f"Place '{space_id}' : available doit être un booléen."
        )
    return available


def parse_spaces_config(
    payload: Mapping[str, Any],
    *,
    source_path: str | Path | None = None,
) -> ParkingSpacesConfig:
    """Valide un objet JSON et retourne une configuration immuable.

    Si ``image_width``/``image_height`` sont fournis, chaque polygone est
    contrôlé par rapport à cette résolution. Sinon, seule la structure du
    polygone est validée ; M4 effectuera le contrôle final contre la frame.
    """

    if not isinstance(payload, Mapping):
        raise ConfigurationError("La configuration doit être un objet JSON.")

    raw_spaces = payload.get("spaces")
    if not isinstance(raw_spaces, list) or not raw_spaces:
        raise ConfigurationError(
            "La configuration doit contenir une liste 'spaces' non vide."
        )

    image_size = _read_image_size(payload)
    camera_id = payload.get("camera_id")
    if camera_id is not None and not isinstance(camera_id, str):
        raise ConfigurationError("camera_id doit être une chaîne.")
    note = payload.get("_note")
    if note is not None and not isinstance(note, str):
        raise ConfigurationError("_note doit être une chaîne.")

    spaces: list[Space] = []
    seen: set[str] = set()
    for index, raw_space in enumerate(raw_spaces):
        if not isinstance(raw_space, Mapping):
            raise ConfigurationError(f"spaces[{index}] doit être un objet JSON.")
        space_id = raw_space.get("id")
        if not isinstance(space_id, str) or not space_id.strip():
            raise ConfigurationError(
                f"spaces[{index}].id doit être une chaîne non vide."
            )
        if space_id in seen:
            raise ConfigurationError(f"Identifiant de place dupliqué : {space_id}")
        seen.add(space_id)

        try:
            polygon = validate_polygon(
                raw_space.get("polygon"),
                None if image_size is None else (image_size[1], image_size[0]),
                min_area=1.0,
            )
        except PolygonError as exc:
            raise ConfigurationError(f"Place '{space_id}' : {exc}") from exc

        spaces.append(
            Space(
                space_id=space_id,
                polygon=polygon,
                available=_parse_available(raw_space, space_id),
            )
        )

    return ParkingSpacesConfig(
        spaces=tuple(spaces),
        image_size=image_size,
        camera_id=camera_id,
        note=note,
        source_path=None if source_path is None else Path(source_path).expanduser(),
    )


def load_spaces_config(path: str | Path) -> ParkingSpacesConfig:
    """Charge et valide un fichier JSON de places."""

    config_path = Path(path).expanduser()
    payload = _read_json(config_path)
    return parse_spaces_config(payload, source_path=config_path)


def save_spaces_config(
    config: ParkingSpacesConfig,
    path: str | Path,
) -> Path:
    """Écrit une configuration validée, avec remplacement atomique.

    La fonction vérifie d'abord que la configuration peut être relue, afin de ne
    jamais produire un fichier que M4 refuserait.
    """

    if not isinstance(config, ParkingSpacesConfig):
        raise ConfigurationError("config doit être une ParkingSpacesConfig.")
    if not config.spaces:
        raise ConfigurationError("La configuration doit contenir au moins une place.")

    payload = config.to_contract_dict()
    # Validation aller-retour avant écriture.
    parse_spaces_config(payload)

    target = Path(path).expanduser()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)
    except OSError as exc:
        raise ConfigurationError(
            f"Impossible d'écrire la configuration : {target} ({exc})"
        ) from exc
    return target


def ensure_unique_space_ids(spaces: Sequence[Space]) -> None:
    """Contrôle rapide des doublons, utile aux outils de sélection M2."""

    seen: set[str] = set()
    duplicates: set[str] = set()
    for space in spaces:
        if not isinstance(space, Space):
            raise ConfigurationError(
                f"Chaque place doit être un Space, reçu {type(space).__name__}."
            )
        if space.space_id in seen:
            duplicates.add(space.space_id)
        seen.add(space.space_id)
    if duplicates:
        raise ConfigurationError(
            "Identifiants de places dupliqués : " + ", ".join(sorted(duplicates))
        )
