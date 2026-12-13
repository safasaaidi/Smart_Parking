from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

OccupancyStatus = Literal["free", "occupied", "uncertain", "unavailable"]

@dataclass
class Space:
    space_id: str
    polygon: list[tuple[int, int]]
    available: bool = True

@dataclass
class OccupancyResult:
    space_id: str
    status: OccupancyStatus
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
e