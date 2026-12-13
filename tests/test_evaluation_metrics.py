"""Tests de l'évaluation — annotations synthétiques clairement identifiées."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from smart_parking.evaluation import (
    EvaluationDataError,
    EvaluationDataset,
    GroundTruthAnnotation,
    PredictionRecord,
    evaluate_detector_dataset,
    evaluate_predictions,
    format_report,
)


def test_perfect_predictions() -> None:
    truth = [
        GroundTruthAnnotation("P01", "free", "case1"),
        GroundTruthAnnotation("P02", "occupied", "case1"),
    ]
    predictions = [
        PredictionRecord("P01", "free", "case1"),
        PredictionRecord("P02", "occupied", "case1"),
    ]

    report = evaluate_predictions(truth, predictions)

    assert report.is_computable
    assert report.accuracy == pytest.approx(1.0)
    assert report.precision["free"] == pytest.approx(1.0)
    assert report.recall["occupied"] == pytest.approx(1.0)
    assert report.f1["occupied"] == pytest.approx(1.0)
    assert report.macro_f1 == pytest.approx(1.0)
    assert report.sample_count == 2
    assert report.support["uncertain"] == 0
    assert report.recall["uncertain"] is None


def test_mixed_confusion_matrix_and_metrics() -> None:
    truth = [
        GroundTruthAnnotation("P01", "free", "c"),
        GroundTruthAnnotation("P02", "occupied", "c"),
        GroundTruthAnnotation("P03", "occupied", "c"),
        GroundTruthAnnotation("P04", "free", "c"),
    ]
    predictions = [
        PredictionRecord("P01", "free", "c"),
        PredictionRecord("P02", "free", "c"),
        PredictionRecord("P03", "occupied", "c"),
        PredictionRecord("P04", "uncertain", "c"),
    ]

    report = evaluate_predictions(truth, predictions)

    assert report.accuracy == pytest.approx(0.5)
    assert report.confusion_matrix["free"]["free"] == 1
    assert report.confusion_matrix["occupied"]["free"] == 1
    assert report.confusion_matrix["occupied"]["occupied"] == 1
    assert report.confusion_matrix["free"]["uncertain"] == 1
    assert report.precision["free"] == pytest.approx(0.5)
    assert report.recall["free"] == pytest.approx(0.5)
    assert report.f1["free"] == pytest.approx(0.5)
    assert report.precision["occupied"] == pytest.approx(1.0)
    assert report.recall["occupied"] == pytest.approx(0.5)
    assert report.f1["occupied"] == pytest.approx(2 / 3)


def test_missing_prediction_counts_as_error_and_is_reported() -> None:
    truth = [
        GroundTruthAnnotation("P01", "free", "c"),
        GroundTruthAnnotation("P02", "occupied", "c"),
    ]
    predictions = [PredictionRecord("P01", "free", "c")]

    report = evaluate_predictions(truth, predictions)

    assert report.accuracy == pytest.approx(0.5)
    assert report.recall["occupied"] == pytest.approx(0.0)
    assert report.f1["occupied"] == pytest.approx(0.0)
    assert report.missing_predictions == ("c::P02",)
    assert any("manquante" in note for note in report.notes)


def test_unexpected_prediction_is_excluded_but_reported() -> None:
    truth = [GroundTruthAnnotation("P01", "free", "c")]
    predictions = [
        PredictionRecord("P01", "free", "c"),
        PredictionRecord("P99", "occupied", "c"),
    ]

    report = evaluate_predictions(truth, predictions)

    assert report.accuracy == pytest.approx(1.0)
    assert report.unexpected_predictions == ("c::P99",)
    assert report.sample_count == 1


def test_no_ground_truth_returns_non_computable_report() -> None:
    report = evaluate_predictions([], [PredictionRecord("P01", "free")])

    assert not report.is_computable
    assert report.accuracy is None
    assert report.macro_f1 is None
    assert all(value is None for value in report.precision.values())
    assert any("Aucune vérité terrain" in note for note in report.notes)


def test_duplicate_annotations_are_rejected() -> None:
    truth = [
        GroundTruthAnnotation("P01", "free", "c"),
        GroundTruthAnnotation("P01", "occupied", "c"),
    ]
    with pytest.raises(EvaluationDataError, match="dupliqué"):
        evaluate_predictions(truth, [])


def test_invalid_status_is_rejected() -> None:
    with pytest.raises(EvaluationDataError, match="statut inconnu"):
        evaluate_predictions(
            [GroundTruthAnnotation("P01", "busy")],  # type: ignore[arg-type]
            [],
        )


def test_ignored_statuses_are_removed() -> None:
    truth = [
        GroundTruthAnnotation("P01", "free", "c"),
        GroundTruthAnnotation("P02", "uncertain", "c"),
    ]
    predictions = [
        PredictionRecord("P01", "free", "c"),
        PredictionRecord("P02", "occupied", "c"),
    ]

    report = evaluate_predictions(truth, predictions, ignore_statuses=("uncertain",))

    assert report.sample_count == 1
    assert report.ignored_count == 1
    assert report.accuracy == pytest.approx(1.0)


def test_format_report_contains_matrix_and_notes() -> None:
    report = evaluate_predictions(
        [GroundTruthAnnotation("P01", "free", "c")],
        [PredictionRecord("P01", "free", "c")],
    )
    text = format_report(report)

    assert "Matrice de confusion" in text
    assert "Accuracy" in text
    assert "free" in text


def _make_synthetic_images(root: Path) -> tuple[Path, Path, Path]:
    images = root / "images"
    images.mkdir(parents=True)
    reference = np.full((100, 100), 100, dtype=np.uint8)
    free = reference.copy()
    occupied = reference.copy()
    y, x = np.indices((60, 60))
    checker = ((x + y) % 2).astype(np.uint8)
    occupied[20:80, 20:80] = np.where(checker == 0, 220, 30).astype(np.uint8)

    reference_path = images / "reference.png"
    free_path = images / "free.png"
    occupied_path = images / "occupied.png"
    assert cv2.imwrite(str(reference_path), reference)
    assert cv2.imwrite(str(free_path), free)
    assert cv2.imwrite(str(occupied_path), occupied)
    return reference_path, free_path, occupied_path


def test_dataset_json_runs_real_detector_on_synthetic_images(tmp_path: Path) -> None:
    reference_path, free_path, occupied_path = _make_synthetic_images(tmp_path)
    payload = {
        "name": "dataset_synthetique_de_test",
        "description": "DONNÉES SYNTHÉTIQUES — ne représentent pas un parking réel.",
        "polygon_reference_size": [100, 100],
        "cases": [
            {
                "id": "free_case",
                "image": str(free_path.relative_to(tmp_path)),
                "reference": str(reference_path.relative_to(tmp_path)),
                "spaces": [
                    {
                        "id": "P01",
                        "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]],
                        "available": True,
                    }
                ],
                "ground_truth": {"P01": "free"},
            },
            {
                "id": "occupied_case",
                "image": str(occupied_path.relative_to(tmp_path)),
                "reference": str(reference_path.relative_to(tmp_path)),
                "spaces": [
                    {
                        "id": "P01",
                        "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]],
                        "available": True,
                    }
                ],
                "ground_truth": {"P01": "occupied"},
            },
        ],
    }
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")

    dataset = EvaluationDataset.from_json(dataset_path)
    report = evaluate_detector_dataset(dataset)

    assert dataset.annotated_count == 2
    assert report.sample_count == 2
    assert report.accuracy == pytest.approx(1.0)
    assert any("SYNTHÉTIQUES" in note for note in report.notes)


def test_dataset_rejects_ground_truth_for_unknown_space(tmp_path: Path) -> None:
    _, free_path, _ = _make_synthetic_images(tmp_path)
    reference_path = tmp_path / "images" / "reference.png"
    payload = {
        "cases": [
            {
                "id": "bad",
                "image": str(free_path.relative_to(tmp_path)),
                "reference": str(reference_path.relative_to(tmp_path)),
                "spaces": [
                    {
                        "id": "P01",
                        "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]],
                    }
                ],
                "ground_truth": {"P02": "free"},
            }
        ]
    }
    dataset_path = tmp_path / "bad.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EvaluationDataError, match="inconnues"):
        EvaluationDataset.from_json(dataset_path)


def test_dataset_missing_image_is_reported(tmp_path: Path) -> None:
    reference = tmp_path / "reference.png"
    assert cv2.imwrite(str(reference), np.full((50, 50), 100, dtype=np.uint8))
    payload = {
        "cases": [
            {
                "id": "missing",
                "image": "does_not_exist.png",
                "reference": "reference.png",
                "spaces": [
                    {
                        "id": "P01",
                        "polygon": [[5, 5], [45, 5], [45, 45], [5, 45]],
                    }
                ],
                "ground_truth": {"P01": "free"},
            }
        ]
    }
    dataset_path = tmp_path / "missing.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")
    dataset = EvaluationDataset.from_json(dataset_path)

    with pytest.raises(EvaluationDataError, match="Image illisible"):
        evaluate_detector_dataset(dataset)
