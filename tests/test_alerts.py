"""Tests M9 — règles d'alertes et recommandations."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from smart_parking.alerts import (
    AlertConfig,
    AlertConfigError,
    AlertEngine,
    AlertInputError,
)
from smart_parking.common.models import OccupancyResult
from smart_parking.history.statistics import OccupancyBucket

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def _result(space_id: str, status: str, time: datetime | None = None) -> OccupancyResult:
    return OccupancyResult(
        space_id=space_id,
        status=status,  # type: ignore[arg-type]
        timestamp=time or NOW,
    )


def _codes(alerts) -> list[str]:
    return [alert.code for alert in alerts]


def test_parking_full_is_critical() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    alerts = engine.evaluate(
        [
            _result("P01", "occupied"),
            _result("P02", "occupied"),
            _result("P03", "unavailable"),
        ],
        now=NOW,
    )

    full = [alert for alert in alerts if alert.code == "parking_full"]
    assert len(full) == 1
    assert full[0].priority == "critical"
    assert "Parking complet" in full[0].message


def test_uncertain_does_not_trigger_definitive_full_alert() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    alerts = engine.evaluate(
        [_result("P01", "occupied"), _result("P02", "uncertain")],
        now=NOW,
    )

    assert "parking_full" not in _codes(alerts)
    assert "parking_full_unconfirmed" in _codes(alerts)
    unconfirmed = next(
        alert for alert in alerts if alert.code == "parking_full_unconfirmed"
    )
    assert unconfirmed.priority == "warning"


def test_almost_full_includes_free_space_recommendation() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    results = [_result(f"P{index:02d}", "occupied") for index in range(1, 10)]
    results.append(_result("P10", "free"))

    alerts = engine.evaluate(results, now=NOW)

    almost = next(alert for alert in alerts if alert.code == "parking_almost_full")
    assert almost.priority == "warning"
    assert almost.details["recommended_space_ids"] == ["P10"]
    assert "P10" in almost.message


def test_recommendation_at_moderate_occupancy() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    alerts = engine.evaluate(
        [
            _result("P01", "occupied"),
            _result("P02", "occupied"),
            _result("P03", "occupied"),
            _result("P04", "free"),
        ],
        now=NOW,
    )

    recommendation = next(
        alert for alert in alerts if alert.code == "parking_recommendation"
    )
    assert recommendation.priority == "info"
    assert recommendation.details["recommended_space_ids"] == ["P04"]


def test_no_recommendation_at_low_occupancy() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    alerts = engine.evaluate(
        [
            _result("P01", "occupied"),
            _result("P02", "free"),
            _result("P03", "free"),
        ],
        now=NOW,
    )
    assert "parking_recommendation" not in _codes(alerts)


def test_transition_alerts_between_seeded_and_current_state() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    engine.seed_statuses([_result("P01", "free"), _result("P02", "occupied")])

    alerts = engine.evaluate(
        [_result("P01", "occupied"), _result("P02", "free")],
        now=NOW,
    )

    assert "space_now_occupied" in _codes(alerts)
    assert "space_now_free" in _codes(alerts)
    assert "space_status_confirmed" not in _codes(alerts)


def test_first_observation_does_not_emit_transition_alert() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    alerts = engine.evaluate([_result("P01", "occupied")], now=NOW)
    assert "space_now_occupied" not in _codes(alerts)


def test_uncertain_does_not_emit_occupied_transition() -> None:
    engine = AlertEngine(
        AlertConfig(uncertain_consecutive_threshold=1, cooldown_seconds=0)
    )
    engine.seed_statuses([_result("P01", "free")])

    alerts = engine.evaluate([_result("P01", "uncertain")], now=NOW)

    assert "space_now_occupied" not in _codes(alerts)
    assert "space_status_confirmed" not in _codes(alerts)
    assert "uncertain_detection" in _codes(alerts)


def test_uncertain_alert_requires_consecutive_observations_and_is_not_repeated() -> None:
    engine = AlertEngine(
        AlertConfig(uncertain_consecutive_threshold=2, cooldown_seconds=0)
    )

    first = engine.evaluate([_result("P01", "uncertain")], now=NOW)
    second = engine.evaluate([_result("P01", "uncertain")], now=NOW + timedelta(minutes=1))
    third = engine.evaluate([_result("P01", "uncertain")], now=NOW + timedelta(minutes=2))

    assert "uncertain_detection" not in _codes(first)
    assert "uncertain_detection" in _codes(second)
    assert "uncertain_detection" not in _codes(third)


def test_uncertain_alert_resets_after_resolution() -> None:
    engine = AlertEngine(
        AlertConfig(uncertain_consecutive_threshold=1, cooldown_seconds=0)
    )
    engine.evaluate([_result("P01", "uncertain")], now=NOW)
    engine.evaluate([_result("P01", "free")], now=NOW + timedelta(minutes=1))
    alerts = engine.evaluate([_result("P01", "uncertain")], now=NOW + timedelta(minutes=2))
    assert "uncertain_detection" in _codes(alerts)


def test_cooldown_prevents_repeated_parking_alert() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=60))
    full = [_result("P01", "occupied"), _result("P02", "occupied")]

    first = engine.evaluate(full, now=NOW)
    second = engine.evaluate(full, now=NOW + timedelta(seconds=30))
    third = engine.evaluate(full, now=NOW + timedelta(seconds=61))

    assert "parking_full" in _codes(first)
    assert "parking_full" not in _codes(second)
    assert "parking_full" in _codes(third)


def test_unavailable_transitions() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    engine.seed_statuses([_result("P01", "free")])
    alerts = engine.evaluate([_result("P01", "unavailable")], now=NOW)
    assert "space_unavailable" in _codes(alerts)

    engine.seed_statuses([_result("P01", "unavailable")])
    alerts = engine.evaluate([_result("P01", "free")], now=NOW + timedelta(minutes=1))
    assert "space_available_again" in _codes(alerts)


def test_multiple_results_for_same_space_uses_latest() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    alerts = engine.evaluate(
        [
            _result("P01", "free", NOW),
            _result("P01", "occupied", NOW + timedelta(seconds=5)),
        ],
        now=NOW + timedelta(seconds=6),
    )
    assert "parking_full" in _codes(alerts)


def test_trend_alert_from_rising_series() -> None:
    series = [
        OccupancyBucket(
            timestamp=NOW + timedelta(hours=index),
            free_seconds=3600 * (1 - rate),
            occupied_seconds=3600 * rate,
            uncertain_seconds=0,
            unavailable_seconds=0,
            observed_seconds=3600,
            occupancy_rate=rate,
        )
        for index, rate in enumerate([0.1, 0.3, 0.7])
    ]
    engine = AlertEngine(AlertConfig(trend_min_points=3, cooldown_seconds=0))

    alerts = engine.evaluate(
        [_result("P01", "occupied"), _result("P02", "free"), _result("P03", "free")],
        occupancy_series=series,
        now=NOW,
    )

    rising = next(alert for alert in alerts if alert.code == "occupancy_rising")
    assert rising.priority == "warning"
    assert rising.details["direction"] == "rising"


def test_priority_sorting_puts_critical_first() -> None:
    engine = AlertEngine(AlertConfig(cooldown_seconds=0))
    engine.seed_statuses([_result("P01", "free"), _result("P02", "occupied")])
    alerts = engine.evaluate(
        [_result("P01", "occupied"), _result("P02", "occupied")],
        now=NOW,
    )
    assert alerts[0].priority == "critical"


def test_config_validation() -> None:
    with pytest.raises(AlertConfigError, match="almost_full_ratio"):
        AlertConfig(almost_full_ratio=1.5)
    with pytest.raises(AlertConfigError, match="recommendation_ratio"):
        AlertConfig(almost_full_ratio=0.5, recommendation_ratio=0.8)
    with pytest.raises(AlertConfigError, match="cooldown_seconds"):
        AlertConfig(cooldown_seconds=-1)
    with pytest.raises(AlertConfigError, match="trend_min_points"):
        AlertConfig(trend_min_points=1)
    with pytest.raises(AlertConfigError, match="inconnues"):
        AlertConfig.from_dict({"seuil_inconnu": 1})


def test_invalid_results_are_rejected() -> None:
    engine = AlertEngine()
    with pytest.raises(AlertInputError, match="OccupancyResult"):
        engine.evaluate(["bad"])  # type: ignore[list-item]
    with pytest.raises(AlertInputError, match="Statut invalide"):
        engine.evaluate([_result("P01", "busy")])
