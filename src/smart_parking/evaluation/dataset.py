"""Jeux de données annotées pour évaluer M4 (images et vidéos)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2

from smart_parking.common.geometry import PolygonError, normalize_polygon
from smart_parking.common.models import OCCUPANCY_STATUSES, OccupancyStatus, Space
from smart_parking.detection import DetectorConfig, detect_all_spaces
from smart_parking.evaluation.metrics import (
    EvaluationDataError,
    EvaluationReport,
    GroundTruthAnnotation,
    PredictionRecord,
    evaluate_predictions,
)


@dataclass(frozen=True)
class EvaluationCase:
    """Un cas annoté : une frame (image ou vidéo) et ses places."""

    case_id: str
    reference_path: Path
    spaces: tuple[Space, ...]
    ground_truth: dict[str, OccupancyStatus]
    image_path: Path | None = None
    video_path: Path | None = None
    timestamp_ms: float | None = None
    frame_index: int | None = None
    polygon_reference_size: tuple[int, int] | None = None
    detector_config: DetectorConfig | None = None

    def __post_init__(self) -> None:
        if not self.case_id or not self.case_id.strip():
            raise EvaluationDataError("case_id doit être une chaîne non vide.")
        if (self.image_path is None) == (self.video_path is None):
            raise EvaluationDataError(
                f"Cas '{self.case_id}' : fournir exactement 'image' ou 'video'."
            )
        if self.timestamp_ms is not None and self.frame_index is not None:
            raise EvaluationDataError(
                f"Cas '{self.case_id}' : timestamp_ms et frame_index sont exclusifs."
            )
        if self.timestamp_ms is not None and self.timestamp_ms < 0:
            raise EvaluationDataError(f"Cas '{self.case_id}' : timestamp_ms doit être >= 0.")
        if self.frame_index is not None and self.frame_index < 0:
            raise EvaluationDataError(f"Cas '{self.case_id}' : frame_index doit être >= 0.")
        if not self.spaces:
            raise EvaluationDataError(f"Cas '{self.case_id}' : aucune place définie.")
        space_ids = [space.space_id for space in self.spaces]
        if len(set(space_ids)) != len(space_ids):
            raise EvaluationDataError(f"Cas '{self.case_id}' : identifiants de places dupliqués.")
        unknown = sorted(set(self.ground_truth) - set(space_ids))
        if unknown:
            raise EvaluationDataError(
                f"Cas '{self.case_id}' : vérité terrain pour des places inconnues : "
                + ", ".join(unknown)
            )
        for space_id, status in self.ground_truth.items():
            if status not in OCCUPANCY_STATUSES:
                raise EvaluationDataError(
                    f"Cas '{self.case_id}', place '{space_id}' : statut invalide {status!r}."
                )


@dataclass(frozen=True)
class EvaluationDataset:
    """Collection de cas annotés, chargée depuis un JSON."""

    name: str
    cases: tuple[EvaluationCase, ...]
    source_path: Path | None = None
    description: str = ""

    @property
    def annotated_count(self) -> int:
        return sum(len(case.ground_truth) for case in self.cases)

    @classmethod
    def from_json(cls, path: str | Path, *, base_dir: str | Path | None = None) -> "EvaluationDataset":
        """Charge un dataset JSON dont les chemins sont relatifs au fichier."""

        dataset_path = Path(path).expanduser()
        if not dataset_path.is_file():
            raise EvaluationDataError(f"Dataset introuvable : {dataset_path}")
        try:
            payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationDataError(f"Dataset illisible : {dataset_path} ({exc})") from exc
        if not isinstance(payload, dict):
            raise EvaluationDataError("Le dataset doit être un objet JSON.")

        root = Path(base_dir) if base_dir is not None else dataset_path.parent
        name = payload.get("name", dataset_path.stem)
        if not isinstance(name, str) or not name.strip():
            raise EvaluationDataError("Le nom du dataset doit être une chaîne non vide.")
        description = payload.get("description", "")
        if not isinstance(description, str):
            raise EvaluationDataError("description doit être une chaîne.")

        global_size = _parse_size(payload.get("polygon_reference_size"), "polygon_reference_size")
        global_config_raw = payload.get("detector_config", {})
        if global_config_raw is None:
            global_config_raw = {}
        if not isinstance(global_config_raw, dict):
            raise EvaluationDataError("detector_config doit être un objet JSON.")

        raw_cases = payload.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            raise EvaluationDataError("Le dataset doit contenir une liste 'cases' non vide.")

        cases: list[EvaluationCase] = []
        seen_ids: set[str] = set()
        for index, raw_case in enumerate(raw_cases):
            case = _parse_case(
                raw_case,
                index=index,
                root=root,
                global_size=global_size,
                global_config_raw=global_config_raw,
            )
            if case.case_id in seen_ids:
                raise EvaluationDataError(f"case_id dupliqué : {case.case_id}")
            seen_ids.add(case.case_id)
            cases.append(case)

        return cls(
            name=name,
            cases=tuple(cases),
            source_path=dataset_path,
            description=description,
        )


def _parse_size(value: Any, field_name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise EvaluationDataError(f"{field_name} doit être [largeur, hauteur].")
    width, height = value
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise EvaluationDataError(f"{field_name} doit contenir deux entiers positifs.")
    return width, height


def _resolve_path(value: Any, root: Path, field_name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationDataError(f"{field_name} doit être un chemin non vide.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path


def _parse_spaces(raw_spaces: Any) -> tuple[Space, ...]:
    if not isinstance(raw_spaces, list) or not raw_spaces:
        raise EvaluationDataError("'spaces' doit être une liste non vide.")
    spaces: list[Space] = []
    seen: set[str] = set()
    for raw_space in raw_spaces:
        if not isinstance(raw_space, dict):
            raise EvaluationDataError("Chaque place doit être un objet JSON.")
        space_id = raw_space.get("id")
        if not isinstance(space_id, str) or not space_id.strip():
            raise EvaluationDataError("Chaque place doit avoir un 'id' non vide.")
        if space_id in seen:
            raise EvaluationDataError(f"Place dupliquée : {space_id}")
        seen.add(space_id)
        try:
            polygon = normalize_polygon(raw_space.get("polygon"))
        except PolygonError as exc:
            raise EvaluationDataError(f"Place '{space_id}' : {exc}") from exc
        available = raw_space.get("available", True)
        if not isinstance(available, bool):
            raise EvaluationDataError(f"Place '{space_id}' : 'available' doit être un booléen.")
        spaces.append(Space(space_id, polygon, available))
    return tuple(spaces)


def _parse_case(
    raw_case: Any,
    *,
    index: int,
    root: Path,
    global_size: tuple[int, int] | None,
    global_config_raw: dict[str, Any],
) -> EvaluationCase:
    if not isinstance(raw_case, dict):
        raise EvaluationDataError(f"cases[{index}] doit être un objet JSON.")
    case_id = raw_case.get("id", f"case_{index + 1}")
    if not isinstance(case_id, str) or not case_id.strip():
        raise EvaluationDataError(f"cases[{index}].id doit être une chaîne non vide.")

    reference_path = _resolve_path(
        raw_case.get("reference"), root, f"cases[{index}].reference"
    )
    image_value = raw_case.get("image")
    video_value = raw_case.get("video")
    image_path = (
        _resolve_path(image_value, root, f"cases[{index}].image")
        if image_value is not None
        else None
    )
    video_path = (
        _resolve_path(video_value, root, f"cases[{index}].video")
        if video_value is not None
        else None
    )

    raw_spaces = raw_case.get("spaces")
    case_size = _parse_size(
        raw_case.get("polygon_reference_size"),
        f"cases[{index}].polygon_reference_size",
    )
    if raw_spaces is None and raw_case.get("spaces_file") is not None:
        spaces_file = _resolve_path(
            raw_case.get("spaces_file"), root, f"cases[{index}].spaces_file"
        )
        raw_spaces, file_size = _load_spaces_file(spaces_file)
        if case_size is None:
            case_size = file_size
    if raw_spaces is None:
        raise EvaluationDataError(
            f"cases[{index}] doit fournir 'spaces' ou 'spaces_file'."
        )
    spaces = _parse_spaces(raw_spaces)

    ground_truth = raw_case.get("ground_truth")
    if not isinstance(ground_truth, dict) or not ground_truth:
        raise EvaluationDataError(
            f"cases[{index}].ground_truth doit être un objet non vide."
        )
    normalized_gt: dict[str, OccupancyStatus] = {}
    for space_id, status in ground_truth.items():
        if not isinstance(space_id, str) or not space_id:
            raise EvaluationDataError(f"cases[{index}] : identifiant de place invalide.")
        if status not in OCCUPANCY_STATUSES:
            raise EvaluationDataError(
                f"cases[{index}] place '{space_id}' : statut invalide {status!r}."
            )
        normalized_gt[space_id] = status  # type: ignore[assignment]

    case_config_raw = raw_case.get("detector_config", {})
    if case_config_raw is None:
        case_config_raw = {}
    if not isinstance(case_config_raw, dict):
        raise EvaluationDataError(f"cases[{index}].detector_config doit être un objet JSON.")
    merged_config = {**global_config_raw, **case_config_raw}
    detector_config = DetectorConfig.from_dict(merged_config) if merged_config else None

    timestamp = raw_case.get("timestamp_ms")
    if timestamp is not None:
        if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
            raise EvaluationDataError(f"cases[{index}].timestamp_ms doit être un nombre.")
        timestamp = float(timestamp)
    frame_index = raw_case.get("frame_index")
    if frame_index is not None:
        if not isinstance(frame_index, int) or isinstance(frame_index, bool):
            raise EvaluationDataError(f"cases[{index}].frame_index doit être un entier.")

    return EvaluationCase(
        case_id=case_id,
        reference_path=reference_path,
        spaces=spaces,
        ground_truth=normalized_gt,
        image_path=image_path,
        video_path=video_path,
        timestamp_ms=timestamp,
        frame_index=frame_index,
        polygon_reference_size=case_size or global_size,
        detector_config=detector_config,
    )


def _load_spaces_file(path: Path) -> tuple[list[dict[str, Any]], tuple[int, int] | None]:
    if not path.is_file():
        raise EvaluationDataError(f"Fichier de places introuvable : {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationDataError(f"Fichier de places illisible : {path} ({exc})") from exc
    if not isinstance(payload, dict):
        raise EvaluationDataError("Le fichier de places doit être un objet JSON.")
    raw_spaces = payload.get("spaces")
    if not isinstance(raw_spaces, list):
        raise EvaluationDataError("Le fichier de places doit contenir une liste 'spaces'.")
    width = payload.get("image_width")
    height = payload.get("image_height")
    size = None
    if width is not None or height is not None:
        size = _parse_size([width, height], "image_width/image_height")
    return raw_spaces, size


def load_case_frame(case: EvaluationCase) -> Any:
    """Charge la frame grayscale d'un cas (image fixe ou position vidéo)."""

    if case.image_path is not None:
        frame = cv2.imread(str(case.image_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise EvaluationDataError(f"Image illisible : {case.image_path}")
        return frame

    assert case.video_path is not None
    capture = cv2.VideoCapture(str(case.video_path))
    if not capture.isOpened():
        raise EvaluationDataError(f"Vidéo illisible : {case.video_path}")
    try:
        if case.frame_index is not None:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(case.frame_index))
        elif case.timestamp_ms is not None:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(case.timestamp_ms))
        ok, frame_bgr = capture.read()
        if not ok or frame_bgr is None:
            raise EvaluationDataError(
                f"Impossible de lire la frame du cas '{case.case_id}' "
                f"(video={case.video_path}, timestamp_ms={case.timestamp_ms}, "
                f"frame_index={case.frame_index})."
            )
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()


def load_case_reference(case: EvaluationCase) -> Any:
    """Charge la référence vide grayscale d'un cas."""

    reference = cv2.imread(str(case.reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise EvaluationDataError(f"Référence illisible : {case.reference_path}")
    return reference


def evaluate_detector_dataset(
    dataset: EvaluationDataset,
    *,
    config: DetectorConfig | None = None,
    ignore_statuses: Sequence[str] = (),
    continue_on_error: bool = False,
) -> EvaluationReport:
    """Exécute M4 sur chaque cas et compare aux annotations.

    ``config`` force une configuration commune ; sinon la configuration du
    dataset/cas est utilisée.
    """

    annotations: list[GroundTruthAnnotation] = []
    predictions: list[PredictionRecord] = []

    for case in dataset.cases:
        frame = load_case_frame(case)
        reference = load_case_reference(case)
        case_config = config or case.detector_config
        results = detect_all_spaces(
            frame,
            reference,
            case.spaces,
            case_config,
            polygon_reference_size=case.polygon_reference_size,
            continue_on_error=continue_on_error,
        )
        results_by_id = {result.space_id: result for result in results}
        for space_id, expected_status in case.ground_truth.items():
            annotations.append(
                GroundTruthAnnotation(space_id, expected_status, case.case_id)
            )
            result = results_by_id.get(space_id)
            if result is None:
                continue
            predictions.append(
                PredictionRecord(space_id, result.status, case.case_id)
            )

    report = evaluate_predictions(
        annotations,
        predictions,
        ignore_statuses=ignore_statuses,
    )
    notes = list(report.notes)
    if dataset.description:
        notes.insert(0, f"Dataset : {dataset.description}")
    report.notes = tuple(notes)
    return report


def evaluate_dataset_file(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
    config: DetectorConfig | None = None,
    ignore_statuses: Sequence[str] = (),
    continue_on_error: bool = False,
) -> EvaluationReport:
    """Raccourci : charge un JSON et évalue le détecteur."""

    dataset = EvaluationDataset.from_json(path, base_dir=base_dir)
    return evaluate_detector_dataset(
        dataset,
        config=config,
        ignore_statuses=ignore_statuses,
        continue_on_error=continue_on_error,
    )
