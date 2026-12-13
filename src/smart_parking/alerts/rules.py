"""M9 — alertes et recommandations à partir des résultats M4 et de M6.

Principes :
- une place ``uncertain`` ne déclenche jamais une alerte définitive d'occupation ;
- les alertes de parking sont calculées sur le dernier résultat connu par place ;
- un cooldown et un état de transition évitent les notifications répétitives ;
- les messages recommandent uniquement des places réellement ``free`` et
  ``available``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from numbers import Real
from typing import Any, Iterable, Literal, Sequence

from smart_parking.common.models import OCCUPANCY_STATUSES, OccupancyResult, utc_now
from smart_parking.history.statistics import (
    OccupancyBucket,
    ParkingStatistics,
    compute_trend,
)

AlertPriority = Literal["info", "warning", "critical"]
_PRIORITY_ORDER: dict[str, int] = {"info": 0, "warning": 1, "critical": 2}


class AlertConfigError(ValueError):
    """Configuration des alertes invalide."""


class AlertInputError(ValueError):
    """Résultats ou paramètres invalides pour le moteur d'alertes."""


@dataclass(frozen=True)
class AlertConfig:
    """Seuils et options des règles d'alerte."""

    almost_full_ratio: float = 0.9
    recommendation_ratio: float = 0.7
    min_capacity_for_parking_alert: int = 1
    enable_transition_alerts: bool = True
    enable_uncertain_alerts: bool = True
    uncertain_consecutive_threshold: int = 2
    enable_recommendations: bool = True
    max_recommended_spaces: int = 3
    cooldown_seconds: float = 300.0
    enable_trend_alerts: bool = True
    trend_min_change_per_hour: float = 0.1
    trend_min_points: int = 3

    def __post_init__(self) -> None:
        errors: list[str] = []
        for name in ("almost_full_ratio", "recommendation_ratio"):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool) or not 0 <= float(value) <= 1:
                errors.append(f"{name} doit être compris entre 0 et 1.")
        if float(self.recommendation_ratio) > float(self.almost_full_ratio):
            errors.append("recommendation_ratio doit être <= almost_full_ratio.")
        if int(self.min_capacity_for_parking_alert) < 1:
            errors.append("min_capacity_for_parking_alert doit être >= 1.")
        if int(self.uncertain_consecutive_threshold) < 1:
            errors.append("uncertain_consecutive_threshold doit être >= 1.")
        if int(self.max_recommended_spaces) < 1:
            errors.append("max_recommended_spaces doit être >= 1.")
        if float(self.cooldown_seconds) < 0:
            errors.append("cooldown_seconds doit être >= 0.")
        if float(self.trend_min_change_per_hour) < 0:
            errors.append("trend_min_change_per_hour doit être >= 0.")
        if int(self.trend_min_points) < 2:
            errors.append("trend_min_points doit être >= 2.")
        if errors:
            raise AlertConfigError(" ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "AlertConfig":
        if not isinstance(values, dict):
            raise AlertConfigError("La configuration doit être un dictionnaire.")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise AlertConfigError("Clés inconnues : " + ", ".join(unknown))
        return cls(**values)


@dataclass(frozen=True)
class Alert:
    """Alerte ou recommandation horodatée."""

    code: str
    priority: AlertPriority
    message: str
    timestamp: datetime
    space_ids: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "priority": self.priority,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "space_ids": list(self.space_ids),
            "details": self.details,
        }


def _as_utc(value: datetime, field_name: str = "timestamp") -> datetime:
    if not isinstance(value, datetime):
        raise AlertInputError(f"{field_name} doit être un datetime.")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class AlertEngine:
    """Moteur d'alertes avec état de transition et cooldown.

    Pour détecter les transitions entre deux exécutions, appeler
    :meth:`seed_statuses` avec les derniers résultats persistés avant
    d'évaluer les nouveaux résultats.
    """

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()
        if not isinstance(self.config, AlertConfig):
            raise AlertInputError("config doit être une AlertConfig.")
        self._last_status: dict[str, str] = {}
        self._last_alert_at: dict[tuple[str, str], datetime] = {}
        self._uncertain_streak: dict[str, int] = {}
        self._uncertain_alerted: set[str] = set()

    def reset(self) -> None:
        """Efface l'état de transition et les cooldowns (tests / redémarrage)."""

        self._last_status.clear()
        self._last_alert_at.clear()
        self._uncertain_streak.clear()
        self._uncertain_alerted.clear()

    def seed_statuses(self, results: Iterable[OccupancyResult]) -> None:
        """Initialise les statuts précédents sans émettre d'alerte."""

        for result in results:
            self._validate_result(result)
            self._last_status[result.space_id] = result.status

    def evaluate(
        self,
        results: Sequence[OccupancyResult],
        *,
        stats: ParkingStatistics | None = None,
        occupancy_series: Sequence[OccupancyBucket] | None = None,
        now: datetime | None = None,
    ) -> list[Alert]:
        """Évalue un snapshot courant et retourne les alertes à afficher."""

        if isinstance(results, (str, bytes)) or not hasattr(results, "__iter__"):
            raise AlertInputError("results doit être une séquence de OccupancyResult.")
        current = self._latest_by_space(results)
        if not current:
            return []
        if stats is not None and not isinstance(stats, ParkingStatistics):
            raise AlertInputError("stats doit être une ParkingStatistics ou None.")
        if now is None:
            now = utc_now()
        now = _as_utc(now, "now")

        alerts: list[Alert] = []
        statuses = [result.status for result in current.values()]
        total = len(statuses)
        unavailable = statuses.count("unavailable")
        free = statuses.count("free")
        occupied = statuses.count("occupied")
        uncertain = statuses.count("uncertain")
        capacity = free + occupied + uncertain
        resolved = free + occupied
        known_ratio = occupied / resolved if resolved > 0 else None

        free_space_ids = tuple(
            sorted(
                space_id
                for space_id, result in current.items()
                if result.status == "free"
            )
        )
        recommended = free_space_ids[: self.config.max_recommended_spaces]

        parking_alert = self._evaluate_parking_level(
            total=total,
            capacity=capacity,
            free=free,
            occupied=occupied,
            uncertain=uncertain,
            unavailable=unavailable,
            known_ratio=known_ratio,
            free_space_ids=free_space_ids,
            recommended=recommended,
            now=now,
        )
        if parking_alert is not None:
            alerts.append(parking_alert)

        if self.config.enable_transition_alerts:
            alerts.extend(self._evaluate_transitions(current, now=now))
        else:
            self._update_statuses(current)

        if self.config.enable_uncertain_alerts:
            alerts.extend(
                self._evaluate_uncertain(current, now=now)
            )

        series = list(occupancy_series) if occupancy_series else []
        if (
            self.config.enable_trend_alerts
            and len(series) >= self.config.trend_min_points
        ):
            trend = compute_trend(
                series,
                min_change_per_hour=self.config.trend_min_change_per_hour,
            )
            if trend.direction == "rising" and trend.slope_per_hour is not None:
                alert = self._alert(
                    code="occupancy_rising",
                    priority="warning",
                    message=(
                        "Tendance d'occupation à la hausse : "
                        f"+{trend.slope_per_hour:.2f} point(s)/heure sur "
                        f"{trend.point_count} tranches."
                    ),
                    now=now,
                    space_ids=(),
                    details=trend.to_dict(),
                )
                if alert is not None:
                    alerts.append(alert)

        # Contexte historique facultatif, sans influencer les décisions.
        if stats is not None and stats.has_data:
            for alert in alerts:
                alert.details.setdefault("historical_occupancy_rate", stats.occupancy_rate)

        alerts.sort(
            key=lambda alert: (
                -_PRIORITY_ORDER.get(alert.priority, -1),
                alert.timestamp,
                alert.code,
                alert.space_ids,
            )
        )
        return alerts

    def _evaluate_parking_level(
        self,
        *,
        total: int,
        capacity: int,
        free: int,
        occupied: int,
        uncertain: int,
        unavailable: int,
        known_ratio: float | None,
        free_space_ids: tuple[str, ...],
        recommended: tuple[str, ...],
        now: datetime,
    ) -> Alert | None:
        if capacity < self.config.min_capacity_for_parking_alert:
            return None

        # Règle stricte : un résultat incertain interdit toute alerte définitive
        # de parking complet. Le cas est traité par ``parking_full_unconfirmed``.
        if free == 0 and occupied > 0 and uncertain == 0:
            return self._alert(
                code="parking_full",
                priority="critical",
                message=(
                    "Parking complet : aucune place libre détectée "
                    f"({occupied} occupée(s), {unavailable} indisponible(s), "
                    f"{total} place(s) au total)."
                ),
                now=now,
                details={
                    "free": free,
                    "occupied": occupied,
                    "uncertain": uncertain,
                    "unavailable": unavailable,
                    "capacity": capacity,
                },
            )

        if free == 0 and uncertain > 0:
            return self._alert(
                code="parking_full_unconfirmed",
                priority="warning",
                message=(
                    "Aucune place libre détectée, mais "
                    f"{uncertain} résultat(s) incertain(s) : vérification "
                    "nécessaire avant de déclarer le parking complet."
                ),
                now=now,
                details={
                    "free": free,
                    "occupied": occupied,
                    "uncertain": uncertain,
                    "unavailable": unavailable,
                    "capacity": capacity,
                },
            )

        if free > 0 and known_ratio is not None:
            if known_ratio >= self.config.almost_full_ratio:
                recommendation = (
                    " Places libres recommandées : " + ", ".join(recommended) + "."
                    if self.config.enable_recommendations and recommended
                    else ""
                )
                return self._alert(
                    code="parking_almost_full",
                    priority="warning",
                    message=(
                        "Parking presque complet : "
                        f"{occupied}/{capacity} place(s) disponible(s) occupée(s), "
                        f"{free} libre(s)." + recommendation
                    ),
                    now=now,
                    details={
                        "free": free,
                        "occupied": occupied,
                        "uncertain": uncertain,
                        "unavailable": unavailable,
                        "capacity": capacity,
                        "known_occupancy_ratio": known_ratio,
                        "recommended_space_ids": list(recommended),
                    },
                )

            if (
                self.config.enable_recommendations
                and recommended
                and known_ratio >= self.config.recommendation_ratio
            ):
                return self._alert(
                    code="parking_recommendation",
                    priority="info",
                    message=(
                        "Occupation élevée "
                        f"({known_ratio:.0%} des places résolues) : "
                        "places libres recommandées : "
                        + ", ".join(recommended)
                        + "."
                    ),
                    now=now,
                    details={
                        "free": free,
                        "occupied": occupied,
                        "uncertain": uncertain,
                        "capacity": capacity,
                        "recommended_space_ids": list(recommended),
                    },
                )
        return None

    def _evaluate_transitions(
        self,
        current: dict[str, OccupancyResult],
        *,
        now: datetime,
    ) -> list[Alert]:
        alerts: list[Alert] = []
        for space_id in sorted(current):
            result = current[space_id]
            previous = self._last_status.get(space_id)
            if previous is not None and previous != result.status:
                transition = self._transition_alert(space_id, previous, result, now)
                if transition is not None:
                    alerts.append(transition)
        self._update_statuses(current)
        return alerts

    def _update_statuses(self, current: dict[str, OccupancyResult]) -> None:
        for space_id, result in current.items():
            self._last_status[space_id] = result.status

    def _transition_alert(
        self,
        space_id: str,
        previous: str,
        result: OccupancyResult,
        now: datetime,
    ) -> Alert | None:
        current = result.status
        details = {"previous_status": previous, "current_status": current}

        if previous == "free" and current == "occupied":
            return self._alert(
                code="space_now_occupied",
                priority="info",
                message=f"Place {space_id} : libre -> occupée.",
                now=now,
                space_ids=(space_id,),
                details=details,
            )
        if previous == "occupied" and current == "free":
            return self._alert(
                code="space_now_free",
                priority="info",
                message=f"Place {space_id} : occupée -> libre (place libérée).",
                now=now,
                space_ids=(space_id,),
                details=details,
            )
        if previous == "uncertain" and current in ("free", "occupied"):
            return self._alert(
                code="space_status_confirmed",
                priority="info",
                message=(
                    f"Place {space_id} : statut confirmé '{current}' après une "
                    "détection incertaine."
                ),
                now=now,
                space_ids=(space_id,),
                details=details,
            )
        if previous == "unavailable" and current in ("free", "occupied", "uncertain"):
            return self._alert(
                code="space_available_again",
                priority="info",
                message=f"Place {space_id} : de nouveau disponible (statut {current}).",
                now=now,
                space_ids=(space_id,),
                details=details,
            )
        if previous in ("free", "occupied", "uncertain") and current == "unavailable":
            return self._alert(
                code="space_unavailable",
                priority="warning",
                message=f"Place {space_id} : devenue indisponible.",
                now=now,
                space_ids=(space_id,),
                details=details,
            )
        return None

    def _evaluate_uncertain(
        self,
        current: dict[str, OccupancyResult],
        *,
        now: datetime,
    ) -> list[Alert]:
        alerts: list[Alert] = []
        for space_id in sorted(current):
            result = current[space_id]
            if result.status == "uncertain":
                streak = self._uncertain_streak.get(space_id, 0) + 1
                self._uncertain_streak[space_id] = streak
                if (
                    streak >= self.config.uncertain_consecutive_threshold
                    and space_id not in self._uncertain_alerted
                ):
                    alert = self._alert(
                        code="uncertain_detection",
                        priority="warning",
                        message=(
                            f"Place {space_id} : détection incertaine depuis "
                            f"{streak} observation(s) consécutive(s) ; "
                            "vérification recommandée. Aucune alerte définitive "
                            "d'occupation n'est émise."
                        ),
                        now=now,
                        space_ids=(space_id,),
                        details={
                            "consecutive_uncertain": streak,
                            "reason": result.metrics.get("reason"),
                        },
                    )
                    if alert is not None:
                        alerts.append(alert)
                        self._uncertain_alerted.add(space_id)
            else:
                self._uncertain_streak[space_id] = 0
                self._uncertain_alerted.discard(space_id)
        return alerts

    def _latest_by_space(
        self,
        results: Sequence[OccupancyResult],
    ) -> dict[str, OccupancyResult]:
        latest: dict[str, OccupancyResult] = {}
        latest_time: dict[str, datetime] = {}
        for result in results:
            self._validate_result(result)
            timestamp = _as_utc(result.timestamp)
            previous_time = latest_time.get(result.space_id)
            if previous_time is None or timestamp >= previous_time:
                latest[result.space_id] = result
                latest_time[result.space_id] = timestamp
        return latest

    @staticmethod
    def _validate_result(result: OccupancyResult) -> None:
        if not isinstance(result, OccupancyResult):
            raise AlertInputError(
                f"Chaque résultat doit être un OccupancyResult, reçu {type(result).__name__}."
            )
        if not isinstance(result.space_id, str) or not result.space_id.strip():
            raise AlertInputError("space_id doit être une chaîne non vide.")
        if result.status not in OCCUPANCY_STATUSES:
            raise AlertInputError(f"Statut invalide : {result.status!r}.")
        _as_utc(result.timestamp, "result.timestamp")

    def _alert(
        self,
        *,
        code: str,
        priority: AlertPriority,
        message: str,
        now: datetime,
        space_ids: tuple[str, ...] = (),
        details: dict[str, Any] | None = None,
    ) -> Alert | None:
        key = (code, "|".join(sorted(space_ids)))
        last = self._last_alert_at.get(key)
        if last is not None:
            elapsed = (now - last).total_seconds()
            if elapsed < self.config.cooldown_seconds:
                return None
        self._last_alert_at[key] = now
        return Alert(
            code=code,
            priority=priority,
            message=message,
            timestamp=now,
            space_ids=space_ids,
            details=details or {},
        )
