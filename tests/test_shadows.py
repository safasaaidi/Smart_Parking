"""Tests M7 — détection et suppression des ombres."""

from __future__ import annotations

import numpy as np
import pytest

from smart_parking.shadows import (
    ShadowConfig,
    ShadowError,
    detect_shadows,
    remove_shadows,
)


def _background() -> np.ndarray:
    return np.full((80, 100, 3), 120, dtype=np.uint8)


def test_detects_dark_gray_patch_as_shadow() -> None:
    background = _background()
    frame = background.copy()
    frame[20:50, 30:70] = 55

    mask = detect_shadows(
        frame,
        background,
        ShadowConfig(morph_kernel_size=1, min_shadow_area=25),
    )

    assert mask.dtype == np.uint8
    assert mask.shape == (80, 100)
    assert np.count_nonzero(mask[20:50, 30:70]) > 0
    assert np.count_nonzero(mask[:10, :10]) == 0


def test_bright_object_is_not_shadow() -> None:
    background = _background()
    frame = background.copy()
    frame[20:50, 30:70] = 200
    mask = detect_shadows(
        frame,
        background,
        ShadowConfig(morph_kernel_size=1, min_shadow_area=0),
    )
    assert np.count_nonzero(mask) == 0


def test_saturated_colored_object_is_not_shadow() -> None:
    background = _background()
    frame = background.copy()
    frame[20:50, 30:70] = (0, 0, 150)  # rouge BGR, saturation élevée
    mask = detect_shadows(
        frame,
        background,
        ShadowConfig(morph_kernel_size=1, min_shadow_area=0),
    )
    assert np.count_nonzero(mask) == 0


def test_remove_shadows_fills_from_background() -> None:
    background = _background()
    frame = background.copy()
    frame[20:50, 30:70] = 55

    result = remove_shadows(
        frame,
        background,
        ShadowConfig(morph_kernel_size=1, min_shadow_area=25),
    )

    assert result.shadow_pixels > 0
    assert 0.0 < result.shadow_ratio < 1.0
    assert np.all(result.image[20:50, 30:70] == 120)
    assert np.array_equal(result.image[:10, :10], frame[:10, :10])


def test_remove_shadows_inpaint_mode() -> None:
    background = _background()
    frame = background.copy()
    frame[20:50, 30:70] = 55
    result = remove_shadows(
        frame,
        background,
        ShadowConfig(morph_kernel_size=1, min_shadow_area=25),
        fill="inpaint",
    )
    assert result.image.shape == frame.shape
    assert result.image.dtype == np.uint8


def test_min_shadow_area_filters_small_patches() -> None:
    background = _background()
    frame = background.copy()
    frame[40:43, 40:43] = 50
    mask = detect_shadows(
        frame,
        background,
        ShadowConfig(morph_kernel_size=1, min_shadow_area=100),
    )
    assert np.count_nonzero(mask) == 0


def test_detect_shadows_validates_inputs() -> None:
    background = _background()
    with pytest.raises(ShadowError, match="même forme"):
        detect_shadows(np.zeros((10, 10, 3), np.uint8), background)
    with pytest.raises(ShadowError, match="BGR"):
        detect_shadows(np.zeros((80, 100), np.uint8), background)
    with pytest.raises(ShadowError, match="uint8"):
        detect_shadows(np.zeros((80, 100, 3), np.float32), background)
    with pytest.raises(ShadowError):
        remove_shadows(background, background, fill="magique")
    with pytest.raises(ShadowError):
        remove_shadows(background, background, inpaint_radius=0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_value_ratio": 0.9, "max_value_ratio": 0.5},
        {"max_value_ratio": 1.5},
        {"max_saturation_difference": 300},
        {"max_hue_difference": 120},
        {"morph_kernel_size": 4},
        {"morph_iterations": -1},
        {"min_shadow_area": -1},
    ],
)
def test_shadow_config_rejects_invalid_values(kwargs) -> None:
    with pytest.raises(ShadowError):
        ShadowConfig(**kwargs)
