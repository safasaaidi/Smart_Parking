"""Décision d'occupation explicable à partir des mesures M4.

Chaque indicateur vote ``free``, ``occupied`` ou s'abstient. Une décision ferme
exige un nombre minimal de votes concordants et l'absence d'un nombre suffisant
de votes contraires. Sinon le statut est ``uncertain``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

from smart_parking.common.models import OccupancyStatus
from smart_parking.detection.config import DetectorConfig
from smart_parking.detection.measurements import SpaceMeasurements


@dataclass(frozen=True)
class IndicatorVote:
    """Vote d'un indicateur, avec les seuils utilisés."""

    indicator: str
    value: float
    unit: str
    free_threshold: float
    occupied_threshold: float
    vote: str  # "free", "occupied" ou "abstain"
    explanation: str


@dataclass(frozen=True)
class DecisionOutcome:
    """Résultat de la règle de décision."""

    status: OccupancyStatus
    free_votes: int
    occupied_votes: int
    abstained_votes: int
    votes: tuple[IndicatorVote, ...]
    reasons: tuple[str, ...]

    def to_metrics(self) -> dict[str, Any]:
        """Représentation JSON-compatible, ajoutée aux métriques M4."""

        return {
            "status": self.status,
            "free_votes": self.free_votes,
            "occupied_votes": self.occupied_votes,
            "abstained_votes": self.abstained_votes,
            "reason": list(self.reasons),
            "indicators": [asdict(vote) for vote in self.votes],
        }


def _indicator_vote(
    indicator: str,
    value: float,
    unit: str,
    free_threshold: float,
    occupied_threshold: float,
) -> IndicatorVote:
    if value <= free_threshold:
        vote = "free"
        explanation = (
            f"{indicator}={value:.3f}{unit} <= seuil libre {free_threshold:.3f}{unit} -> free"
        )
    elif value >= occupied_threshold:
        vote = "occupied"
        explanation = (
            f"{indicator}={value:.3f}{unit} >= seuil occupé "
            f"{occupied_threshold:.3f}{unit} -> occupied"
        )
    else:
        vote = "abstain"
        explanation = (
            f"{indicator}={value:.3f}{unit} dans la zone d'incertitude "
            f"({free_threshold:.3f} ; {occupied_threshold:.3f}){unit} -> abstention"
        )
    return IndicatorVote(
        indicator=indicator,
        value=float(value),
        unit=unit,
        free_threshold=float(free_threshold),
        occupied_threshold=float(occupied_threshold),
        vote=vote,
        explanation=explanation,
    )


def decide_status(
    measurements: SpaceMeasurements,
    config: DetectorConfig,
) -> DecisionOutcome:
    """Applique les règles de vote et retourne un statut justifié."""

    votes: list[IndicatorVote] = [
        _indicator_vote(
            "diff_changed_ratio",
            measurements.diff_changed_ratio,
            "",
            config.diff_ratio_free,
            config.diff_ratio_occupied,
        ),
        _indicator_vote(
            "diff_mean",
            measurements.diff_mean,
            " niveaux",
            config.diff_mean_free,
            config.diff_mean_occupied,
        ),
        _indicator_vote(
            "std_intensity",
            measurements.std_intensity,
            " niveaux",
            config.std_free,
            config.std_occupied,
        ),
    ]
    if config.enable_edge_vote:
        votes.append(
            _indicator_vote(
                "edge_density",
                measurements.edge_density,
                "",
                config.edge_density_free,
                config.edge_density_occupied,
            )
        )

    free_votes = sum(1 for vote in votes if vote.vote == "free")
    occupied_votes = sum(1 for vote in votes if vote.vote == "occupied")
    abstained_votes = sum(1 for vote in votes if vote.vote == "abstain")

    reasons: list[str] = []
    strong_free = free_votes >= config.min_free_votes
    strong_occupied = occupied_votes >= config.min_occupied_votes

    if strong_occupied and not strong_free:
        status: OccupancyStatus = "occupied"
        reasons.append(
            f"{occupied_votes} vote(s) occupé(s) >= minimum "
            f"{config.min_occupied_votes}, votes libres insuffisants ({free_votes})."
        )
    elif strong_free and not strong_occupied:
        status = "free"
        reasons.append(
            f"{free_votes} vote(s) libre(s) >= minimum "
            f"{config.min_free_votes}, votes occupés insuffisants ({occupied_votes})."
        )
    elif strong_free and strong_occupied:
        status = "uncertain"
        reasons.append(
            "Votes contradictoires : "
            f"{free_votes} libre(s) et {occupied_votes} occupé(s)."
        )
    else:
        status = "uncertain"
        reasons.append(
            "Aucune décision ferme : "
            f"{free_votes} libre(s), {occupied_votes} occupé(s), "
            f"{abstained_votes} abstention(s)."
        )

    for vote in votes:
        reasons.append(vote.explanation)

    if not config.enable_edge_vote:
        reasons.append("Indicateur edge_density mesuré mais non votant (désactivé).")

    return DecisionOutcome(
        status=status,
        free_votes=free_votes,
        occupied_votes=occupied_votes,
        abstained_votes=abstained_votes,
        votes=tuple(votes),
        reasons=tuple(reasons),
    )


def status_from_votes(
    free_votes: int,
    occupied_votes: int,
    config: DetectorConfig,
) -> OccupancyStatus:
    """Version courte utilisée par les tests et la documentation."""

    strong_free = free_votes >= config.min_free_votes
    strong_occupied = occupied_votes >= config.min_occupied_votes
    if strong_occupied and not strong_free:
        return "occupied"
    if strong_free and not strong_occupied:
        return "free"
    return "uncertain"


def count_votes(votes: Iterable[IndicatorVote]) -> tuple[int, int, int]:
    """Compte les votes libre/occupé/abstention."""

    free = occupied = abstained = 0
    for vote in votes:
        if vote.vote == "free":
            free += 1
        elif vote.vote == "occupied":
            occupied += 1
        else:
            abstained += 1
    return free, occupied, abstained
