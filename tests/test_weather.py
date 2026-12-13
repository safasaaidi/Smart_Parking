"""Tests M10 — scénarios météo synthétiques."""

from __future__ import annotations

import numpy as np
import pytest

from smart_parking.weather import (
    WEATHER_CONDITIONS,
    WeatherConfig,
    WeatherError,
    apply_weather,
    describe_weather,
    generate_weather_variants,
)


def _image() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(30, 220, (96, 128, 3), dtype=np.uint8)


def test_all_conditions_preserve_shape_and_dtype() -> None:
    image = _image()
    for condition in WEATHER_CONDITIONS:
        result = apply_weather(image, WeatherConfig(condition, intensity=0.7, seed=1))
        assert result.shape == image.shape
        assert result.dtype == np.uint8


def test_clear_returns_unchanged_copy() -> None:
    image = _image()
    result = apply_weather(image, WeatherConfig("clear"))
    assert np.array_equal(result, image)
    assert result is not image


def test_night_darkens_and_fog_brightens() -> None:
    image = _image()
    night = apply_weather(image, WeatherConfig("night", intensity=1.0))
    fog = apply_weather(image, WeatherConfig("fog", intensity=1.0))
    assert float(night.mean()) < float(image.mean())
    assert float(fog.mean()) > float(image.mean())


def test_snow_adds_white_pixels() -> None:
    image = np.full((120, 160, 3), 80, dtype=np.uint8)
    snow = apply_weather(image, WeatherConfig("snow", intensity=1.0, seed=0))
    assert np.count_nonzero(np.all(snow >= 250, axis=2)) > 0


def test_rain_is_reproducible_and_seed_dependent() -> None:
    image = np.full((160, 200, 3), 80, dtype=np.uint8)
    first = apply_weather(image, WeatherConfig("rain", intensity=1.0, seed=7))
    second = apply_weather(image, WeatherConfig("rain", intensity=1.0, seed=7))
    third = apply_weather(image, WeatherConfig("rain", intensity=1.0, seed=8))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)


def test_grayscale_images_are_supported() -> None:
    gray = np.full((60, 80), 100, dtype=np.uint8)
    for condition in WEATHER_CONDITIONS:
        result = apply_weather(gray, WeatherConfig(condition, intensity=0.6, seed=3))
        assert result.shape == gray.shape
        assert result.dtype == np.uint8


def test_generate_weather_variants() -> None:
    variants = generate_weather_variants(_image(), intensity=0.5, seed=0)
    assert set(variants) == set(WEATHER_CONDITIONS)
    assert all(image.shape == (96, 128, 3) for image in variants.values())


def test_weather_rejects_invalid_inputs() -> None:
    with pytest.raises(WeatherError, match="Condition inconnue"):
        WeatherConfig("tempete")  # type: ignore[arg-type]
    with pytest.raises(WeatherError, match="intensity"):
        WeatherConfig("rain", intensity=1.5)
    with pytest.raises(WeatherError, match="intensity"):
        WeatherConfig("rain", intensity="fort")  # type: ignore[arg-type]
    with pytest.raises(WeatherError, match="seed"):
        WeatherConfig("rain", seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(WeatherError, match="uint8"):
        apply_weather(np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(WeatherError, match="2D"):
        apply_weather(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(WeatherError):
        describe_weather("inconnu")  # type: ignore[arg-type]


def test_describe_weather_marks_synthetic() -> None:
    for condition in WEATHER_CONDITIONS:
        assert "SYNTHÉTIQUE" in describe_weather(condition)
