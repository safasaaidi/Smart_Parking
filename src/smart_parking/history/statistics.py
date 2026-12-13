"""Statistiques temporelles calculées à partir des événements d'occupation.

Les événements ne sont pas des snapshots périodiques : on reconstitue des
intervalles de statut entre deux changements. Le taux d'occupation est défini
comme ``temps occupé / (temps libre + temps occupé)``. Le temps incertain et le
temps indisponible sont rapportés séparément et exclus de ce ratio.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Literal, Mapping, Sequence

from smart_parking.common.models import OCCUPANCY_STATUSES, OccupancyResult

TrendDirection = Literal["rising", "falling", "stable", "unknown"]


class StatisticsError(ValueError):
    """Période ou paramètres statistiques invalides."""


def normalize_period(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    """Valide une période et normalise les timestamps en UTC."""

    if not isinstance(start, datetime) or not isinstance(end, datetime):
        raise StatisticsError("start et end doivent être des datetime.")
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    if end <= start:
        raise StatisticsError("La fin de période doit être strictement après le début.")
    return start, end


@dataclass(frozen=True)
class StatusInterval:
    """Intervalle ``[start, end)`` pendant lequel une place a un statut."""

    start: datetime
    end: datetime
    status: str

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()


def build_intervals(
    events: Sequence[OccupancyResult],
    start: datetime,
    end: datetime,
) -> list[StatusInterval]:
    """Reconstitue les intervalles de statut d'une place.

    L'état est prolongé jusqu'à la fin de période (hypothèse explicite : le
    dernier statut connu reste valide). Avant le premier événement, l'état est
    inconnu et n'est donc pas compté.
    """

    start, end = normalize_period(start, end)
    ordered = sorted(events, key=lambda event: event.timestamp)
    if not ordered:
        return []

    last_before: OccupancyResult | None = None
    upcoming: list[OccupancyResult] = []
    for event in ordered:
        timestamp = _as_utc(event.timestamp)
        if timestamp <= start:
            last_before = event
        elif timestamp < end:
            upcoming.append(event)
        else:
            break

    intervals: list[StatusInterval] = []
    if last_before is None:
        if not upcoming:
            return []
        cursor = max(start, _as_utc(upcoming[0].timestamp))
        current = upcoming[0]
        for event in upcoming[1:]:
            event_time = _as_utc(event.timestamp)
            if event_time > cursor:
                intervals.append(StatusInterval(cursor, event_time, current.status))
            current = event
            cursor = max(cursor, event_time)
        if cursor < end:
            intervals.append(StatusInterval(cursor, end, current.status))
    else:
        cursor = start
        current = last_before
        for event in upcoming:
            event_time = _as_utc(event.timestamp)
            if event_time > cursor:
                intervals.append(StatusInterval(cursor, event_time, current.status))
            current = event
            cursor = max(cursor, event_time)
        if cursor < end:
            intervals.append(StatusInterval(cursor, end, current.status))

    return [interval for interval in intervals if interval.end > interval.start]


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class SpaceOccupancySummary:
    """Synthèse temporelle pour une place."""

    space_id: str
    event_count: int
    observed_seconds: float
    status_seconds: dict[str, float]
    occupancy_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParkingStatistics:
    """Synthèse temporelle de toutes les places observées."""

    start: datetime
    end: datetime
    total_events: int
    observed_seconds: float
    status_seconds: dict[str, float]
    occupancy_rate: float | None
    per_space: dict[str, SpaceOccupancySummary] = field(default_factory=dict)

    @property
    def has_data(self) -> bool:
        return self.total_events > 0 or self.observed_seconds > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "total_events": self.total_events,
            "observed_seconds": self.observed_seconds,
            "status_seconds": self.status_seconds,
            "occupancy_rate": self.occupancy_rate,
            "per_space": {
                space_id: summary.to_dict()
                for space_id, summary in self.per_space.items()
            },
        }


def summarize_space(
    space_id: str,
    events: Sequence[OccupancyResult],
    start: datetime,
    end: datetime,
) -> SpaceOccupancySummary:
    """Calcule la synthèse d'une place sur une période."""

    start, end = normalize_period(start, end)
    intervals = build_intervals(events, start, end)
    status_seconds = {status: 0.0 for status in OCCUPANCY_STATUSES}
    for interval in intervals:
        if interval.status in status_seconds:
            status_seconds[interval.status] += interval.seconds

    observed_seconds = sum(status_seconds.values())
    resolved = status_seconds["free"] + status_seconds["occupied"]
    occupancy_rate = (
        status_seconds["occupied"] / resolved if resolved > 0 else None
    )
    event_count = sum(
        1
        for event in events
        if start <= _as_utc(event.timestamp) < end
    )
    return SpaceOccupancySummary(
        space_id=space_id,
        event_count=event_count,
        observed_seconds=observed_seconds,
        status_seconds=status_seconds,
        occupancy_rate=occupancy_rate,
    )


def compute_parking_statistics(
    events_by_space: Mapping[str, Sequence[OccupancyResult]],
    start: datetime,
    end: datetime,
) -> ParkingStatistics:
    """Agrège les synthèses des places et calcule le taux global."""

    start, end = normalize_period(start, end)
    per_space: dict[str, SpaceOccupancySummary] = {}
    status_seconds = {status: 0.0 for status in OCCUPANCY_STATUSES}
    total_events = 0

    for space_id in sorted(events_by_space):
        summary = summarize_space(space_id, events_by_space[space_id], start, end)
        per_space[space_id] = summary
        total_events += summary.event_count
        for status in OCCUPANCY_STATUSES:
            status_seconds[status] += summary.status_seconds[status]

    observed_seconds = sum(status_seconds.values())
    resolved = status_seconds["free"] + status_seconds["occupied"]
    occupancy_rate = (
        status_seconds["occupied"] / resolved if resolved > 0 else None
    )
    return ParkingStatistics(
        start=start,
        end=end,
        total_events=total_events,
        observed_seconds=observed_seconds,
        status_seconds=status_seconds,
        occupancy_rate=occupancy_rate,
        per_space=per_space,
    )


@dataclass(frozen=True)
class OccupancyBucket:
    """Tranche temporelle pour le graphique d'évolution."""

    timestamp: datetime
    free_seconds: float
    occupied_seconds: float
    uncertain_seconds: float
    unavailable_seconds: float
    observed_seconds: float
    occupancy_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_occupancy_series(
    events_by_space: Mapping[str, Sequence[OccupancyResult]],
    start: datetime,
    end: datetime,
    *,
    bucket_seconds: float = 3600.0,
    max_buckets: int = 2000,
) -> list[OccupancyBucket]:
    """Répartit les intervalles dans des tranches et calcule leur taux d'occupation."""

    start, end = normalize_period(start, end)
    if not isinstance(bucket_seconds, (int, float)) or isinstance(bucket_seconds, bool):
        raise StatisticsError("bucket_seconds doit être un nombre.")
    if bucket_seconds <= 0:
        raise StatisticsError("bucket_seconds doit être strictement positif.")
    if max_buckets < 1:
        raise StatisticsError("max_buckets doit être >= 1.")

    duration_seconds = (end - start).total_seconds()
    bucket_count = max(1, math.ceil(duration_seconds / bucket_seconds))
    if bucket_count > max_buckets:
        raise StatisticsError(
            f"Trop de tranches ({bucket_count} > {max_buckets}). "
            "Augmentez bucket_seconds ou réduisez la période."
        )

    buckets: list[dict[str, float]] = [
        {status: 0.0 for status in OCCUPANCY_STATUSES} for _ in range(bucket_count)
    ]
    step = timedelta(seconds=float(bucket_seconds))

    for space_id in sorted(events_by_space):
        intervals = build_intervals(events_by_space[space_id], start, end)
        for interval in intervals:
            bucket_index = int(
                (interval.start - start).total_seconds() // bucket_seconds
            )
            while 0 <= bucket_index < bucket_count:
                bucket_start = start + bucket_index * step
                bucket_end = min(bucket_start + step, end)
                if bucket_start >= interval.end:
                    break
                overlap_start = max(interval.start, bucket_start)
                overlap_end = min(interval.end, bucket_end)
                overlap = (overlap_end - overlap_start).total_seconds()
                if overlap > 0 and interval.status in buckets[bucket_index]:
                    buckets[bucket_index][interval.status] += overlap
                bucket_index += 1

    result: list[OccupancyBucket] = []
    for index, seconds in enumerate(buckets):
        resolved = seconds["free"] + seconds["occupied"]
        occupancy_rate = (
            seconds["occupied"] / resolved if resolved > 0 else None
        )
        result.append(
            OccupancyBucket(
                timestamp=start + index * step,
                free_seconds=seconds["free"],
                occupied_seconds=seconds["occupied"],
                uncertain_seconds=seconds["uncertain"],
                unavailable_seconds=seconds["unavailable"],
                observed_seconds=sum(seconds.values()),
                occupancy_rate=occupancy_rate,
            )
        )
    return result


@dataclass(frozen=True)
class OccupancyTrend:
    """Tendance linéaire simple du taux d'occupation observé."""

    slope_per_hour: float | None
    direction: TrendDirection
    change: float | None
    point_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_trend(
    series: Iterable[OccupancyBucket],
    *,
    min_change_per_hour: float = 0.05,
) -> OccupancyTrend:
    """Calcule une pente par moindres carrés sur les points non nuls.

    ``min_change_per_hour`` est un seuil de lecture, pas une probabilité.
    """

    points = [
        (bucket.timestamp, bucket.occupancy_rate)
        for bucket in series
        if bucket.occupancy_rate is not None
    ]
    if len(points) < 2:
        return OccupancyTrend(None, "unknown", None, len(points))

    first_time = points[0][0]
    xs = [(timestamp - first_time).total_seconds() / 3600.0 for timestamp, _ in points]
    ys = [float(rate) for _, rate in points]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    if variance_x == 0:
        slope = 0.0
    else:
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / variance_x
    change = ys[-1] - ys[0]
    if slope > min_change_per_hour:
        direction: TrendDirection = "rising"
    elif slope < -min_change_per_hour:
        direction = "falling"
    else:
        direction = "stable"
    return OccupancyTrend(
        slope_per_hour=float(slope),
        direction=direction,
        change=float(change),
        point_count=len(points),
    )
