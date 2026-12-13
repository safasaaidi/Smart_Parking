"""Test d'intégration M4 -> M6 -> M9 -> M5 -> évaluation (données synthétiques)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from smart_parking.alerts import AlertEngine
from smart_parking.common.models import Space
from smart_parking.dashboard import annotate_parking, summarize_results
from smart_parking.detection import detect_all_spaces
from smart_parking.evaluation import (
    GroundTruthAnnotation,
    PredictionRecord,
    evaluate_predictions,
)
from smart_parking.history import HistoryRepository


def _synthetic_scene() -> tuple[np.ndarray, np.ndarray, list[Space]]:
    """Une place libre et trois places occupées par un motif texturé."""

    reference = np.full((220, 500), 100, dtype=np.uint8)
    frame = reference.copy()

    y, x = np.indices((110, 110))
    checker = ((x + y) % 2).astype(np.uint8)
    patch = np.where(checker == 0, 220, 30).astype(np.uint8)
    frame[40:150, 155:265] = patch
    frame[40:150, 285:395] = patch
    frame[40:150, 415:495] = patch[:, :80]

    spaces = [
        Space("P01", [(20, 30), (130, 30), (130, 160), (20, 160)]),
        Space("P02", [(150, 30), (260, 30), (260, 160), (150, 160)]),
        Space("P03", [(280, 30), (390, 30), (390, 160), (280, 160)]),
        Space("P04", [(410, 30), (490, 30), (490, 160), (410, 160)]),
    ]
    return frame, reference, spaces


def test_end_to_end_detection_history_alerts_dashboard_and_evaluation(tmp_path) -> None:
    frame, reference, spaces = _synthetic_scene()

    results = detect_all_spaces(frame, reference, spaces)
    assert [result.status for result in results] == [
        "free",
        "occupied",
        "occupied",
        "occupied",
    ]
    assert all(result.confidence is None for result in results)
    assert all("decision" in result.metrics for result in results)

    summary = summarize_results(results)
    assert summary.total == 4
    assert summary.free == 1
    assert summary.occupied == 3
    assert summary.occupancy_rate == pytest.approx(0.75)

    repository = HistoryRepository(tmp_path / "history.db")
    first_ids = repository.record_many(results)
    second_ids = repository.record_many(results)

    assert all(event_id is not None for event_id in first_ids)
    assert all(event_id is None for event_id in second_ids)
    assert repository.get_status_counts() == {
        "free": 1,
        "occupied": 3,
        "uncertain": 0,
        "unavailable": 0,
    }

    start = min(result.timestamp for result in results) - timedelta(seconds=1)
    end = start + timedelta(hours=1)
    statistics = repository.get_statistics(start, end)

    assert statistics.total_events == 4
    assert statistics.occupancy_rate == pytest.approx(0.75, rel=1e-4)
    assert statistics.status_seconds["free"] > 0
    assert statistics.status_seconds["occupied"] > 0

    series = repository.get_occupancy_series(
        start,
        end,
        bucket_seconds=900,
    )
    assert len(series) == 4
    assert series[0].occupancy_rate == pytest.approx(0.75, rel=1e-4)

    alerts = AlertEngine().evaluate(results, stats=statistics, now=end)
    recommendation = next(
        alert for alert in alerts if alert.code == "parking_recommendation"
    )
    assert recommendation.details["recommended_space_ids"] == ["P01"]

    annotated = annotate_parking(frame, spaces, results)
    assert annotated.shape == (220, 500, 3)
    assert not np.array_equal(annotated, np.dstack([frame] * 3))

    report = evaluate_predictions(
        [
            GroundTruthAnnotation(result.space_id, result.status, "scene")
            for result in results
        ],
        [
            PredictionRecord(result.space_id, result.status, "scene")
            for result in results
        ],
    )
    assert report.accuracy == pytest.approx(1.0)
    assert report.macro_f1 == pytest.approx(1.0)
    assert report.sample_count == 4
