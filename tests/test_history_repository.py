"""Tests M6 — persistance SQLite et statistiques temporelles."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from smart_parking.common.models import OccupancyResult
from smart_parking.history import (
    HistoryRepository,
    HistoryStorageError,
    HistoryValidationError,
    StatisticsError,
    compute_occupancy_series,
    compute_parking_statistics,
    compute_trend,
)

T0 = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)


def _result(
    space_id: str,
    status: str,
    timestamp: datetime,
    *,
    metrics: dict | None = None,
    confidence: float | None = None,
) -> OccupancyResult:
    return OccupancyResult(
        space_id=space_id,
        status=status,  # type: ignore[arg-type]
        timestamp=timestamp,
        confidence=confidence,
        metrics=metrics or {"source": "test"},
    )


def _repo(tmp_path: Path) -> HistoryRepository:
    return HistoryRepository(tmp_path / "history.db")


def test_repository_creates_database_and_records_result(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert repo.db_path.exists()

    event_id = repo.record(_result("P01", "free", T0))

    assert isinstance(event_id, int)
    latest = repo.get_latest_result("P01")
    assert latest is not None
    assert latest.space_id == "P01"
    assert latest.status == "free"
    assert latest.timestamp == T0
    assert repo.get_latest_result("UNKNOWN") is None


def test_data_persists_between_repository_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "history.db"
    HistoryRepository(db_path).record(_result("P01", "occupied", T0))

    reopened = HistoryRepository(db_path)
    history = reopened.get_history(space_id="P01")

    assert [result.status for result in history] == ["occupied"]


def test_deduplication_skips_identical_consecutive_status(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert repo.record(_result("P01", "free", T0)) is not None
    assert repo.record(_result("P01", "free", T0 + timedelta(seconds=10))) is None
    assert repo.record(_result("P01", "occupied", T0 + timedelta(seconds=20))) is not None
    assert repo.record(_result("P01", "free", T0 + timedelta(seconds=30))) is not None
    assert repo.count_events(space_id="P01") == 3


def test_dedupe_window_allows_periodic_snapshot(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "free", T0))
    assert (
        repo.record(
            _result("P01", "free", T0 + timedelta(seconds=10)),
            dedupe_window_seconds=60,
        )
        is None
    )
    assert (
        repo.record(
            _result("P01", "free", T0 + timedelta(seconds=61)),
            dedupe_window_seconds=60,
        )
        is not None
    )


def test_force_inserts_even_if_status_is_identical(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "free", T0))
    assert repo.record(_result("P01", "free", T0 + timedelta(seconds=1)), force=True)
    assert repo.count_events(space_id="P01") == 2


def test_get_history_filters_period_status_limit_and_order(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "free", T0))
    repo.record(_result("P01", "occupied", T0 + timedelta(hours=1)))
    repo.record(_result("P01", "uncertain", T0 + timedelta(hours=2)))
    repo.record(_result("P02", "occupied", T0 + timedelta(hours=1)))

    first_hour = repo.get_history(
        start=T0,
        end=T0 + timedelta(hours=1),
    )
    assert [(r.space_id, r.status) for r in first_hour] == [("P01", "free")]

    occupied = repo.get_history(statuses=("occupied",))
    assert {r.space_id for r in occupied} == {"P01", "P02"}

    newest = repo.get_history(space_id="P01", limit=2, ascending=False)
    assert [r.status for r in newest] == ["uncertain", "occupied"]


def test_timestamps_are_normalized_to_utc(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    local = T0.astimezone(timezone(timedelta(hours=2)))
    repo.record(_result("P01", "free", local))

    stored = repo.get_history(space_id="P01")[0]
    assert stored.timestamp.tzinfo is not None
    assert stored.timestamp == T0
    assert stored.timestamp.utcoffset() == timedelta(0)


def test_naive_timestamps_are_interpreted_as_utc(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    naive = datetime(2026, 1, 1, 8, 0)
    repo.record(_result("P01", "free", naive))
    stored = repo.get_history(space_id="P01")[0]
    assert stored.timestamp == T0


def test_metrics_with_numpy_values_are_serialized(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    metrics = {"ratio": np.float32(0.25), "array": np.array([1, 2, 3])}
    repo.record(_result("P01", "free", T0, metrics=metrics))

    stored = repo.get_history(space_id="P01")[0]
    assert stored.metrics["ratio"] == pytest.approx(0.25)
    assert stored.metrics["array"] == [1, 2, 3]


def test_get_current_results_and_status_counts(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "free", T0))
    repo.record(_result("P01", "occupied", T0 + timedelta(minutes=5)))
    repo.record(_result("P02", "free", T0))
    repo.record(_result("P03", "uncertain", T0))
    repo.record(_result("P04", "unavailable", T0))

    current = repo.get_current_results()
    assert current["P01"].status == "occupied"
    assert repo.get_status_counts() == {
        "free": 1,
        "occupied": 1,
        "uncertain": 1,
        "unavailable": 1,
    }


def test_statistics_are_time_weighted(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "free", T0))
    repo.record(_result("P01", "occupied", T0 + timedelta(hours=1)))
    repo.record(_result("P01", "free", T0 + timedelta(hours=3)))

    stats = repo.get_statistics(T0, T0 + timedelta(hours=4))

    assert stats.has_data
    assert stats.total_events == 3
    assert stats.status_seconds["free"] == pytest.approx(7200)
    assert stats.status_seconds["occupied"] == pytest.approx(7200)
    assert stats.observed_seconds == pytest.approx(14400)
    assert stats.occupancy_rate == pytest.approx(0.5)
    assert stats.per_space["P01"].occupancy_rate == pytest.approx(0.5)


def test_statistics_do_not_invent_data_before_first_event(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "occupied", T0))

    stats = repo.get_statistics(T0 - timedelta(hours=2), T0 + timedelta(hours=2))

    assert stats.observed_seconds == pytest.approx(7200)
    assert stats.status_seconds["occupied"] == pytest.approx(7200)
    assert stats.status_seconds["free"] == pytest.approx(0)


def test_statistics_empty_period_has_no_rate(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    stats = repo.get_statistics(T0, T0 + timedelta(hours=1))
    assert not stats.has_data
    assert stats.occupancy_rate is None


def test_occupancy_series_buckets(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    repo.record(_result("P01", "free", T0))
    repo.record(_result("P01", "occupied", T0 + timedelta(hours=1)))
    repo.record(_result("P01", "free", T0 + timedelta(hours=3)))

    series = repo.get_occupancy_series(
        T0,
        T0 + timedelta(hours=4),
        bucket_seconds=3600,
    )

    assert [bucket.occupancy_rate for bucket in series] == pytest.approx(
        [0.0, 1.0, 1.0, 0.0]
    )
    assert all(bucket.observed_seconds == pytest.approx(3600) for bucket in series)


def test_series_rejects_too_many_buckets(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(HistoryValidationError, match="Trop de tranches"):
        repo.get_occupancy_series(
            T0,
            T0 + timedelta(days=10),
            bucket_seconds=1,
            max_buckets=100,
        )


def test_compute_trend_from_series() -> None:
    from smart_parking.history.statistics import OccupancyBucket

    series = [
        OccupancyBucket(T0 + timedelta(hours=i), 3600, 0, 0, 0, 3600, rate)
        for i, rate in enumerate([0.1, 0.3, 0.6, 0.8])
    ]
    trend = compute_trend(series)
    assert trend.direction == "rising"
    assert trend.slope_per_hour is not None
    assert trend.slope_per_hour > 0


def test_multi_space_statistics_aggregation() -> None:
    events = {
        "P01": [_result("P01", "free", T0)],
        "P02": [_result("P02", "occupied", T0)],
    }
    stats = compute_parking_statistics(events, T0, T0 + timedelta(hours=1))
    assert stats.observed_seconds == pytest.approx(7200)
    assert stats.occupancy_rate == pytest.approx(0.5)


def test_series_validation_errors() -> None:
    with pytest.raises(StatisticsError, match="strictement positif"):
        compute_occupancy_series({}, T0, T0 + timedelta(hours=1), bucket_seconds=0)
    with pytest.raises(StatisticsError, match="strictement après"):
        compute_occupancy_series({}, T0, T0)


def test_invalid_results_are_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(HistoryValidationError, match="Statut invalide"):
        repo.record(_result("P01", "busy", T0))
    with pytest.raises(HistoryValidationError, match="confidence"):
        repo.record(_result("P01", "free", T0, confidence=1.5))
    with pytest.raises(HistoryValidationError, match="dictionnaire"):
        repo.record(
            OccupancyResult("P01", "free", T0, metrics=[])  # type: ignore[arg-type]
        )
    with pytest.raises(HistoryValidationError, match="JSON"):
        repo.record(_result("P01", "free", T0, metrics={"bad": {1, 2}}))


def test_invalid_period_is_rejected(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(HistoryValidationError, match="strictement après"):
        repo.get_statistics(T0, T0)
    with pytest.raises(HistoryValidationError, match=">= start"):
        repo.get_history(start=T0, end=T0 - timedelta(seconds=1))


def test_memory_database_is_refused() -> None:
    with pytest.raises(HistoryValidationError, match="fichier SQLite"):
        HistoryRepository(":memory:")


def test_corrupted_metrics_raise_storage_error(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with sqlite3.connect(repo.db_path) as connection:
        connection.execute(
            """
            INSERT INTO detection_events
                (space_id, status, timestamp_utc, confidence, metrics_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("P01", "free", T0.isoformat(), None, "not-json", T0.isoformat()),
        )
        connection.commit()

    with pytest.raises(HistoryStorageError, match="corrompues"):
        repo.get_history(space_id="P01")


def test_record_many_returns_ids_or_none(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    ids = repo.record_many(
        [
            _result("P01", "free", T0),
            _result("P01", "free", T0 + timedelta(seconds=1)),
            _result("P01", "occupied", T0 + timedelta(seconds=2)),
        ]
    )
    assert ids[0] is not None
    assert ids[1] is None
    assert ids[2] is not None
