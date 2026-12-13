"""Tests M5 — fonctions de présentation et sources de données."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from smart_parking.alerts import Alert
from smart_parking.common.models import OccupancyResult, Space
from smart_parking.dashboard import presentation, sources
from smart_parking.history.statistics import OccupancyBucket, compute_parking_statistics

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)


def _result(space_id: str, status: str, time: datetime | None = None) -> OccupancyResult:
    return OccupancyResult(
        space_id=space_id,
        status=status,  # type: ignore[arg-type]
        timestamp=time or NOW,
        metrics={"diff_mean": 3.0, "decision": {"reason": ["test"]}},
    )


def test_summarize_results_excludes_uncertain_and_unavailable_from_rate() -> None:
    results = [
        _result("P01", "free"),
        _result("P02", "free"),
        _result("P03", "occupied"),
        _result("P04", "uncertain"),
        _result("P05", "unavailable"),
    ]

    summary = presentation.summarize_results(results)

    assert summary.total == 5
    assert summary.available_capacity == 4
    assert summary.resolved == 3
    assert summary.occupancy_rate == pytest.approx(1 / 3)
    assert summary.occupancy_percentage == pytest.approx(100 / 3)


def test_latest_results_by_space_keeps_most_recent() -> None:
    results = [
        _result("P01", "free", NOW),
        _result("P01", "occupied", NOW + timedelta(seconds=1)),
        _result("P02", "free", NOW),
    ]
    latest = presentation.latest_results_by_space(results)
    assert latest["P01"].status == "occupied"
    assert latest["P02"].status == "free"


def test_annotate_parking_returns_bgr_copy_with_drawings() -> None:
    frame = np.full((100, 120), 100, dtype=np.uint8)
    spaces = [
        Space("P01", [(5, 5), (50, 5), (50, 50), (5, 50)]),
        Space("P02", [(60, 5), (110, 5), (110, 50), (60, 50)]),
    ]
    results = [_result("P01", "free"), _result("P02", "occupied")]

    annotated = presentation.annotate_parking(
        frame, spaces, results, selected_space_id="P02"
    )

    assert annotated.shape == (100, 120, 3)
    assert not np.array_equal(annotated, cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    assert annotated[10, 10].tolist() != [100, 100, 100]


def test_annotate_parking_scales_polygons_explicitly() -> None:
    frame = np.full((200, 200), 100, dtype=np.uint8)
    space = Space("P01", [(10, 10), (40, 10), (40, 40), (10, 40)])
    annotated = presentation.annotate_parking(
        frame,
        [space],
        [_result("P01", "free")],
        polygon_reference_size=(100, 100),
    )
    assert annotated.shape == (200, 200, 3)


def test_status_colors_and_labels() -> None:
    assert presentation.status_color("free") == presentation.STATUS_COLORS["free"]
    assert presentation.status_color(None) == presentation.UNKNOWN_COLOR
    assert presentation.status_label("occupied") == "occupée"
    assert presentation.status_label(None) == "inconnu"


def test_results_and_metrics_dataframes() -> None:
    result = _result("P01", "free")
    frame = presentation.results_to_dataframe([result])
    metrics = presentation.metrics_to_dataframe(result)

    assert list(frame.columns) == [
        "place",
        "statut",
        "libellé",
        "horodatage UTC",
        "confiance",
        "nb métriques",
    ]
    assert frame.loc[0, "confiance"] == "non calibrée"
    assert set(metrics.columns) == {"métrique", "valeur"}


def test_statistics_and_series_dataframes() -> None:
    events = {"P01": [_result("P01", "free", NOW)]}
    stats = compute_parking_statistics(events, NOW, NOW + timedelta(hours=1))
    series = [
        OccupancyBucket(NOW, 3600, 0, 0, 0, 3600, 0.0),
        OccupancyBucket(NOW + timedelta(hours=1), 0, 3600, 0, 0, 3600, 1.0),
    ]

    stats_frame = presentation.statistics_to_dataframe(stats)
    series_frame = presentation.series_to_dataframe(series)

    assert list(stats_frame["place"]) == ["P01"]
    assert "taux occupation (%)" in series_frame.columns
    assert len(series_frame) == 2


def test_alerts_dataframe() -> None:
    alert = Alert(
        code="parking_full",
        priority="critical",
        message="Complet",
        timestamp=NOW,
        space_ids=("P01",),
    )
    frame = presentation.alerts_to_dataframe([alert])
    assert frame.loc[0, "priorité"] == "critical"
    assert frame.loc[0, "places"] == "P01"


def test_format_duration() -> None:
    assert presentation.format_duration(59) == "0 min"
    assert presentation.format_duration(3660) == "1 h 01 min"


def test_parse_space_config_valid() -> None:
    payload = {
        "image_width": 100,
        "image_height": 50,
        "camera_id": "cam",
        "spaces": [
            {"id": "P01", "polygon": [[5, 5], [45, 5], [45, 40], [5, 40]], "available": True}
        ],
    }
    config = sources.parse_space_config(payload)
    assert config.image_size == (100, 50)
    assert config.spaces[0].space_id == "P01"


def test_parse_space_config_rejects_out_of_bounds_polygon() -> None:
    payload = {
        "image_width": 100,
        "image_height": 50,
        "spaces": [
            {"id": "P01", "polygon": [[5, 5], [200, 5], [200, 40], [5, 40]]}
        ],
    }
    with pytest.raises(sources.DataSourceError, match="hors image"):
        sources.parse_space_config(payload)


def test_build_snapshot_rejects_dimension_mismatch() -> None:
    config = sources.SpaceConfig(
        spaces=(Space("P01", [(5, 5), [45, 5], [45, 40], [5, 40]]),)  # type: ignore[list-item]
    )
    with pytest.raises(sources.DataSourceError, match="Dimensions incompatibles"):
        sources.build_snapshot(
            np.zeros((100, 100), dtype=np.uint8),
            np.zeros((90, 100), dtype=np.uint8),
            config,
            source_label="test",
            is_demo=True,
        )


def test_decode_uploaded_image_and_json() -> None:
    image = np.full((20, 20), 128, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    decoded = sources.decode_uploaded_image(encoded.tobytes())
    assert np.array_equal(decoded, image)

    payload = sources.decode_uploaded_json(b'{"spaces": []}')
    assert payload == {"spaces": []}

    with pytest.raises(sources.DataSourceError, match="JSON invalide"):
        sources.decode_uploaded_json(b"not-json")


def _write_demo_layout(root: Path) -> None:
    (root / "config").mkdir(parents=True)
    (root / "data" / "outputs").mkdir(parents=True)
    reference = np.full((100, 100), 100, dtype=np.uint8)
    occupied = reference.copy()
    occupied[20:80, 20:80] = 200
    cv2.imwrite(str(root / "data" / "outputs" / "reference_vide.png"), reference)
    cv2.imwrite(str(root / "data" / "outputs" / "seule_rouge_occupee.png"), occupied)
    cv2.imwrite(
        str(root / "data" / "outputs" / "places_occupees.png"),
        np.zeros((50, 50), dtype=np.uint8),
    )
    payload = {
        "image_width": 100,
        "image_height": 100,
        "spaces": [
            {"id": "P01", "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]]}
        ],
        "_note": "démo test",
    }
    (root / "config" / "parking_spaces.demo.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_load_demo_snapshot_and_discover_compatible_frames(tmp_path: Path) -> None:
    _write_demo_layout(tmp_path)

    snapshot = sources.load_demo_snapshot(tmp_path)
    frames = sources.discover_demo_frames(tmp_path)

    assert snapshot.is_demo
    assert snapshot.spaces[0].space_id == "P01"
    assert snapshot.frame_gray.shape == snapshot.reference_gray.shape
    assert [item["label"] for item in frames] == [
        "Une place occupée",
        "Référence vide",
    ]


def test_snapshot_provider_protocol() -> None:
    class Provider:
        def load_snapshot(self) -> sources.ParkingSnapshot:
            raise NotImplementedError

    assert isinstance(Provider(), sources.SnapshotProvider)
