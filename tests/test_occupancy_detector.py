"""Tests unitaires M4 — détection d'occupation sur images synthétiques."""

from __future__ import annotations

from datetime import timezone

import numpy as np
import pytest

from smart_parking.common.models import Space
from smart_parking.detection import (
    DetectionInputError,
    DetectorConfig,
    DetectorConfigError,
    detect_all_spaces,
    detect_space_occupancy,
)


def _reference(height: int = 200, width: int = 300, value: int = 100) -> np.ndarray:
    return np.full((height, width), value, dtype=np.uint8)


def _space(
    polygon: list[tuple[int, int]] | None = None,
    *,
    space_id: str = "P01",
    available: bool = True,
) -> Space:
    return Space(
        space_id=space_id,
        polygon=polygon or [(40, 40), (160, 40), (160, 160), (40, 160)],
        available=available,
    )


def _occupied_frame(reference: np.ndarray) -> np.ndarray:
    """Voiture synthétique très texturée dans la place (pattern damier)."""

    frame = reference.copy()
    y, x = np.indices((100, 100))
    checker = ((x + y) % 2).astype(np.uint8)
    frame[50:150, 50:150] = np.where(checker == 0, 220, 30).astype(np.uint8)
    return frame


def test_free_place_with_identical_reference() -> None:
    reference = _reference()
    result = detect_space_occupancy(reference, reference, _space())

    assert result.status == "free"
    assert result.confidence is None
    assert result.metrics["diff_changed_ratio"] == pytest.approx(0.0)
    assert result.metrics["diff_mean"] == pytest.approx(0.0)
    assert "decision" in result.metrics


def test_occupied_place_with_textured_object() -> None:
    reference = _reference()
    frame = _occupied_frame(reference)

    result = detect_space_occupancy(frame, reference, _space())

    assert result.status == "occupied"
    assert result.metrics["diff_changed_ratio"] >= 0.08
    assert result.metrics["decision"]["occupied_votes"] >= 2
    assert result.metrics["decision"]["reason"]


def test_uncertain_when_all_indicators_are_in_hysteresis_band() -> None:
    reference = _reference()
    frame = reference.copy()
    # 25 % de la place change modérément : les indicateurs restent entre les
    # seuils libre/occupé choisis pour ce test.
    frame[55:105, 55:105] = 150

    config = DetectorConfig(
        diff_ratio_free=0.01,
        diff_ratio_occupied=0.50,
        diff_mean_free=1.0,
        diff_mean_occupied=30.0,
        std_free=1.0,
        std_occupied=60.0,
        enable_edge_vote=False,
        min_free_votes=2,
        min_occupied_votes=2,
    )
    result = detect_space_occupancy(frame, reference, _space(), config)

    assert result.status == "uncertain"
    assert result.metrics["decision"]["free_votes"] == 0
    assert result.metrics["decision"]["occupied_votes"] == 0


def test_unavailable_space_returns_without_reading_images() -> None:
    result = detect_space_occupancy(None, None, _space(available=False))  # type: ignore[arg-type]

    assert result.status == "unavailable"
    assert result.metrics["reason"] == "space_unavailable"
    assert result.confidence is None


@pytest.mark.parametrize(
    "frame, reference, message",
    [
        (None, _reference(), "numpy.ndarray"),
        ("image", _reference(), "numpy.ndarray"),
        (np.zeros((20, 20, 3), dtype=np.uint8), _reference(), "niveaux de gris"),
        (np.zeros((20, 20), dtype=np.float32), _reference(), "uint8"),
        (np.zeros((50, 50), dtype=np.uint8), _reference(), "Dimensions incompatibles"),
        (_reference(), None, "référence vide"),
    ],
)
def test_invalid_images_are_rejected(frame, reference, message: str) -> None:
    with pytest.raises(DetectionInputError, match=message):
        detect_space_occupancy(frame, reference, _space())


def test_polygon_with_too_few_points_is_rejected() -> None:
    reference = _reference()
    with pytest.raises(DetectionInputError, match="au moins 3 points"):
        detect_space_occupancy(reference, reference, _space([(10, 10), (20, 20)]))


def test_polygon_outside_frame_has_actionable_error() -> None:
    reference = _reference()
    polygon = [(300, 10), (400, 10), (400, 100), (300, 100)]
    with pytest.raises(DetectionInputError, match="polygon_reference_size"):
        detect_space_occupancy(reference, reference, _space(polygon))


def test_explicit_polygon_scaling_between_resolutions() -> None:
    reference = _reference(height=200, width=200)
    polygon_100 = [(10, 10), (40, 10), (40, 40), (10, 40)]
    space = Space("P01", polygon_100)

    result = detect_space_occupancy(
        reference,
        reference,
        space,
        polygon_reference_size=(100, 100),
    )

    assert result.status == "free"
    assert result.metrics["mask_pixels"] > 0


def test_batch_detection_preserves_order_and_unavailable_status() -> None:
    reference = _reference()
    spaces = [
        _space(space_id="P01"),
        _space(space_id="P02", available=False),
        _space(space_id="P03", polygon=[(10, 10), (30, 10), (30, 30), (10, 30)]),
    ]
    results = detect_all_spaces(reference, reference, spaces)

    assert [result.space_id for result in results] == ["P01", "P02", "P03"]
    assert [result.status for result in results] == ["free", "unavailable", "free"]


def test_batch_duplicate_ids_are_rejected() -> None:
    reference = _reference()
    with pytest.raises(DetectionInputError, match="dupliqués"):
        detect_all_spaces(
            reference,
            reference,
            [_space(space_id="P01"), _space(space_id="P01")],
        )


def test_batch_continue_on_error_returns_uncertain_for_bad_polygon() -> None:
    reference = _reference()
    spaces = [
        _space(space_id="P01"),
        _space(space_id="P02", polygon=[(10, 10), (2000, 10), (2000, 2000)]),
    ]

    results = detect_all_spaces(reference, reference, spaces, continue_on_error=True)

    assert results[0].status == "free"
    assert results[1].status == "uncertain"
    assert results[1].metrics["reason"] == "input_error"


def test_result_timestamp_is_timezone_aware_utc() -> None:
    reference = _reference()
    result = detect_space_occupancy(reference, reference, _space())
    assert result.timestamp.tzinfo is not None
    assert result.timestamp.utcoffset() == timezone.utc.utcoffset(None)


def test_invalid_config_type_is_rejected() -> None:
    reference = _reference()
    with pytest.raises(DetectionInputError, match="DetectorConfig"):
        detect_space_occupancy(reference, reference, _space(), {"bad": "config"})  # type: ignore[arg-type]


def test_config_rejects_incoherent_thresholds() -> None:
    with pytest.raises(DetectorConfigError, match="diff_ratio_free"):
        DetectorConfig(diff_ratio_free=0.5, diff_ratio_occupied=0.1)
    with pytest.raises(DetectorConfigError, match="morph_kernel_size"):
        DetectorConfig(morph_kernel_size=4)
    with pytest.raises(DetectorConfigError, match="Canny"):
        DetectorConfig(canny_low=200, canny_high=100)


def test_config_from_dict_rejects_unknown_keys() -> None:
    with pytest.raises(DetectorConfigError, match="inconnues"):
        DetectorConfig.from_dict({"seuil_magique": 42})
