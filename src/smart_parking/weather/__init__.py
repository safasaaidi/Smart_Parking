"""M10 — scénarios météo synthétiques (pluie, brouillard, nuit, neige)."""

from smart_parking.weather.scenarios import (
    WEATHER_CONDITIONS,
    WeatherCondition,
    WeatherConfig,
    WeatherError,
    apply_weather,
    describe_weather,
    generate_weather_variants,
)

__all__ = [
    "WEATHER_CONDITIONS",
    "WeatherCondition",
    "WeatherConfig",
    "WeatherError",
    "apply_weather",
    "describe_weather",
    "generate_weather_variants",
]
