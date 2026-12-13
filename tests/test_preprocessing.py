"""Tests M3 — prétraitement (gris, CLAHE, flou)."""

from __future__ import annotations

import numpy as np
import pytest

from smart_parking.preprocessing import (
    ImagePreprocessor,
    PreprocessConfig,
    PreprocessError,
    preprocess_image,
    to_grayscale,
)


def test_to_grayscale_accepts_bgr_bgra_and_gray() -> None:
    bgr = np.zeros((10, 12, 3), dtype=np.uint8)
    bgr[:, :, 2] = 100  # rouge
    gray = to_grayscale(bgr)
    assert gray.shape == (10, 12)
    assert gray.dtype == np.uint8
    assert gray[0, 0] > 0

    bgra = np.dstack([bgr, np.full((10, 12), 255, dtype=np.uint8)])
    assert to_grayscale(bgra).shape == (10, 12)

    already = np.full((10, 12), 42, dtype=np.uint8)
    assert np.array_equal(to_grayscale(already), already)


def test_to_grayscale_rejects_bad_images() -> None:
    with pytest.raises(PreprocessError, match="uint8"):
        to_grayscale(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(PreprocessError, match="2D ou 3D"):
        to_grayscale(np.zeros((10, 10, 10), dtype=np.uint8))
    with pytest.raises(PreprocessError, match="numpy.ndarray"):
        to_grayscale([[1, 2]])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"use_clahe": 1},
        {"clahe_clip_limit": 0},
        {"clahe_tile_grid_size": (0, 8)},
        {"clahe_tile_grid_size": (8,)},
        {"blur_kernel_size": 4},
        {"blur_kernel_size": 0},
        {"blur_sigma": -1.0},
    ],
)
def test_preprocess_config_rejects_invalid_values(kwargs) -> None:
    with pytest.raises(PreprocessError):
        PreprocessConfig(**kwargs)


def test_preprocess_image_is_deterministic_and_grayscale() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    first = preprocess_image(image)
    second = preprocess_image(image)
    assert first.shape == (40, 50)
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_blur_reduces_high_frequency_noise() -> None:
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, (60, 60), dtype=np.uint8)
    config = PreprocessConfig(use_clahe=False, blur_kernel_size=7)
    blurred = preprocess_image(noise, config)
    assert float(np.std(blurred)) < float(np.std(noise))


def test_kernel_one_disables_blur() -> None:
    image = np.zeros((20, 20), dtype=np.uint8)
    image[::2, ::2] = 255
    config = PreprocessConfig(use_clahe=False, blur_kernel_size=1)
    assert np.array_equal(preprocess_image(image, config), image)


def test_clahe_increases_local_contrast() -> None:
    image = np.tile(np.arange(100, 112, dtype=np.uint8), (40, 1))
    config = PreprocessConfig(use_clahe=True, use_blur=False)
    enhanced = preprocess_image(image, config)
    assert int(enhanced.max()) - int(enhanced.min()) > int(image.max()) - int(image.min())


def test_preprocessor_process_pair_requires_same_dimensions() -> None:
    preprocessor = ImagePreprocessor(PreprocessConfig(use_clahe=False, use_blur=False))
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    reference = np.zeros((20, 30, 3), dtype=np.uint8)
    frame_gray, reference_gray = preprocessor.process_pair(frame, reference)
    assert frame_gray.shape == reference_gray.shape == (20, 30)

    with pytest.raises(PreprocessError, match="mêmes dimensions"):
        preprocessor.process_pair(frame, np.zeros((21, 30, 3), dtype=np.uint8))


def test_preprocessor_rejects_wrong_config() -> None:
    with pytest.raises(PreprocessError):
        ImagePreprocessor({"use_blur": True})  # type: ignore[arg-type]
    with pytest.raises(PreprocessError):
        preprocess_image(np.zeros((5, 5), np.uint8), {"use_blur": True})  # type: ignore[arg-type]
