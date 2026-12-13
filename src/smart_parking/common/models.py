"""Modèles de données partagés par tous les modules Smart Parking.

Le contrat public est décrit dans ``docs/data_contract.md``. Les noms de champs
existants (``space_id``, ``polygon``, ``available``, ``status``, ``timestamp``,
``confidence``, ``metrics``) sont conservés pour rester compatibles avec les
modules M1/M2/M3/M7/M8/M10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

OccupancyStatus = Literal["free", "occupied", "uncertain", "unavailable"]

#: Ordre stable utilisé par les tableaux de bord, l'évaluation et SQLite.
OCCUPANCY_STATUSES: tuple[OccupancyStatus, ...] = (
    "free",
    "occupied",
    "uncertain",
    "unavailable",
)


def utc_now() -> datetime:
    """Retourne l'instant courant en UTC, avec information de fuseau."""

    return datetime.now(timezone.utc)


@dataclass
class Space:
    """Une place de parking décrite par un identifiant et un polygone.

    ``polygon`` est exprimé dans la résolution de référence de la caméra
    (celle du fichier de configuration M2). Si la frame traitée possède une
    autre résolution, la mise à l'échelle doit être demandée explicitement au
    détecteur via ``polygon_reference_size``.
    """

    space_id: str
    polygon: list[tuple[int, int]]
    available: bool = True

    def to_contract_dict(self) -> dict[str, Any]:
        """Sérialise la place au format JSON du contrat partagé."""

        return {
            "id": self.space_id,
            "polygon": [list(point) for point in self.polygon],
            "available": self.available,
        }


@dataclass
class OccupancyResult:
    """Résultat d'occupation d'une place à un instant donné.

    ``confidence`` reste ``None`` tant qu'une méthode de calibration n'a pas
    été validée sur des données annotées. Le détecteur expose les mesures qui
    justifient sa décision dans ``metrics`` plutôt qu'un score inventé.
    """

    space_id: str
    status: OccupancyStatus
    timestamp: datetime = field(default_factory=utc_now)
    confidence: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_contract_dict(self) -> dict[str, Any]:
        """Sérialise le résultat au format JSON du contrat partagé."""

        return {
            "space_id": self.space_id,
            "status": self.status,
            "timestamp": self.timestamp.isoformat(),
            "confidence": self.confidence,
            "metrics": self.metrics,
        }
