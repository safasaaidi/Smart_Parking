"""Fonctions pures du dashboard : synthèse, annotation et tableaux.

Ce module ne dépend pas de Streamlit : il peut être testé sans lancer l'UI.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd

from smart_parking.common.geometry import (
    PolygonError,
    scale_polygon,
    validate_polygon,
)
from smart_parking.common.models import (
    OCCUPANCY_STATUSES,
    OccupancyResult,
    Space,
)
from smart_parking.history.statistics import OccupancyBucket, ParkingStatistics
from smart_parking.alerts.rules import Alert

# Couleurs BGR OpenCV.
STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "free": (0, 170, 0),
    "occupied": (0, 0, 220),
    "uncertain": (0, 165, 255),
    "unavailable": (120, 120, 120),
}
UNKNOWN_COLOR = (80, 80, 80)
SELECTED_COLOR = (255, 255, 0)

STATUS_LABELS_FR: dict[str, str] = {
    "free": "libre",
    "occupied": "occupée",
    "uncertain": "incertaine",
    "unavailable": "indisponible",
}


@dataclass(frozen=True)
class ParkingSummary:
    """Compteurs et taux d'occupation d'un snapshot."""

    total: int
    free: int
    occupied: int
    uncertain: int
    unavailable: int
    available_capacity: int
    resolved: int
    occupancy_rate: float | None
    occupancy_percentage: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def latest_results_by_space(
    results: Sequence[OccupancyResult],
) -> dict[str, OccupancyResult]:
    """Garde le résultat le plus récent pour chaque place."""

    latest: dict[str, OccupancyResult] = {}
    latest_time: dict[str, datetime] = {}
    for result in results:
        timestamp = result.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        previous = latest_time.get(result.space_id)
        if previous is None or timestamp >= previous:
            latest[result.space_id] = result
            latest_time[result.space_id] = timestamp
    return latest


def summarize_results(results: Sequence[OccupancyResult]) -> ParkingSummary:
    """Calcule les compteurs affichés en haut du dashboard.

    Le taux d'occupation est ``occupées / (libres + occupées)``. Les statuts
    incertain et indisponible sont affichés séparément et exclus du ratio.
    """

    latest = latest_results_by_space(results)
    counts = {status: 0 for status in OCCUPANCY_STATUSES}
    for result in latest.values():
        if result.status in counts:
            counts[result.status] += 1
    total = sum(counts.values())
    available_capacity = total - counts["unavailable"]
    resolved = counts["free"] + counts["occupied"]
    occupancy_rate = counts["occupied"] / resolved if resolved > 0 else None
    return ParkingSummary(
        total=total,
        free=counts["free"],
        occupied=counts["occupied"],
        uncertain=counts["uncertain"],
        unavailable=counts["unavailable"],
        available_capacity=available_capacity,
        resolved=resolved,
        occupancy_rate=occupancy_rate,
        occupancy_percentage=None if occupancy_rate is None else 100.0 * occupancy_rate,
    )


def status_color(status: str | None) -> tuple[int, int, int]:
    """Couleur BGR d'un statut (gris si inconnu)."""

    return STATUS_COLORS.get(status or "", UNKNOWN_COLOR)


def status_label(status: str | None) -> str:
    return STATUS_LABELS_FR.get(status or "", "inconnu")


def _display_polygon(
    space: Space,
    frame_shape: Sequence[int],
    polygon_reference_size: Sequence[int] | None,
) -> list[tuple[int, int]] | None:
    height, width = int(frame_shape[0]), int(frame_shape[1])
    try:
        if polygon_reference_size is not None and tuple(polygon_reference_size) != (width, height):
            return scale_polygon(space.polygon, tuple(polygon_reference_size), (width, height))
        return validate_polygon(space.polygon, frame_shape)
    except (PolygonError, ValueError):
        return None


def annotate_parking(
    frame: np.ndarray,
    spaces: Sequence[Space],
    results: Sequence[OccupancyResult],
    *,
    selected_space_id: str | None = None,
    polygon_reference_size: Sequence[int] | None = None,
    show_legend: bool = True,
) -> np.ndarray:
    """Dessine les polygones et leurs statuts sur une copie de la frame.

    La frame peut être BGR ou grayscale. Une image couleur BGR est retournée.
    """

    if not isinstance(frame, np.ndarray):
        raise ValueError("frame doit être un numpy.ndarray.")
    if frame.ndim == 2:
        canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 3:
        canvas = frame.copy()
    else:
        raise ValueError("frame doit être grayscale (H,W) ou BGR (H,W,3).")

    latest = latest_results_by_space(results)
    overlay = canvas.copy()

    for space in spaces:
        polygon = _display_polygon(space, canvas.shape, polygon_reference_size)
        if polygon is None:
            continue
        status = latest.get(space.space_id).status if space.space_id in latest else None
        color = status_color(status)
        points = np.asarray(polygon, dtype=np.int32)
        cv2.fillPoly(overlay, [points], color)
        thickness = 4 if space.space_id == selected_space_id else 2
        border_color = SELECTED_COLOR if space.space_id == selected_space_id else color
        cv2.polylines(canvas, [points], True, border_color, thickness, cv2.LINE_AA)

        center = points.mean(axis=0).astype(int)
        text = f"{space.space_id} {status_label(status)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        cv2.putText(
            canvas,
            text,
            (int(center[0]) - 40, int(center[1])),
            font,
            scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            text,
            (int(center[0]) - 40, int(center[1])),
            font,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    canvas = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)
    # Redessiner les bordures au-dessus du mélange pour garder des contours nets.
    for space in spaces:
        polygon = _display_polygon(space, canvas.shape, polygon_reference_size)
        if polygon is None:
            continue
        status = latest.get(space.space_id).status if space.space_id in latest else None
        color = SELECTED_COLOR if space.space_id == selected_space_id else status_color(status)
        thickness = 4 if space.space_id == selected_space_id else 2
        cv2.polylines(
            canvas,
            [np.asarray(polygon, dtype=np.int32)],
            True,
            color,
            thickness,
            cv2.LINE_AA,
        )

    if show_legend:
        _draw_legend(canvas)
    return canvas


def _draw_legend(canvas: np.ndarray) -> None:
    entries = [("free", "libre"), ("occupied", "occupée"), ("uncertain", "incertaine"), ("unavailable", "indisponible")]
    x, y = 12, 12
    width = 190
    height = 30 + 22 * len(entries)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (30, 30, 30), -1)
    canvas[:] = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)
    for index, (status, label) in enumerate(entries):
        row_y = y + 24 + index * 22
        cv2.rectangle(canvas, (x + 12, row_y - 10), (x + 30, row_y + 2), status_color(status), -1)
        cv2.putText(
            canvas,
            label,
            (x + 38, row_y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def results_to_dataframe(results: Sequence[OccupancyResult]) -> pd.DataFrame:
    """Tableau des résultats pour ``st.dataframe``."""

    rows = []
    for result in results:
        rows.append(
            {
                "place": result.space_id,
                "statut": result.status,
                "libellé": status_label(result.status),
                "horodatage UTC": result.timestamp.astimezone(timezone.utc).isoformat()
                if result.timestamp.tzinfo
                else result.timestamp.replace(tzinfo=timezone.utc).isoformat(),
                "confiance": "non calibrée" if result.confidence is None else result.confidence,
                "nb métriques": len(result.metrics),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["place", "statut", "libellé", "horodatage UTC", "confiance", "nb métriques"],
    )


def metrics_to_dataframe(result: OccupancyResult) -> pd.DataFrame:
    """Aplatit les métriques d'un résultat en tableau clé/valeur lisible."""

    rows: list[dict[str, Any]] = []
    for key, value in sorted(result.metrics.items()):
        if isinstance(value, (dict, list, tuple)):
            display = json.dumps(value, ensure_ascii=False, default=str)
        elif value is None:
            display = "None"
        else:
            display = value
        rows.append({"métrique": key, "valeur": display})
    return pd.DataFrame(rows, columns=["métrique", "valeur"])


def statistics_to_dataframe(stats: ParkingStatistics) -> pd.DataFrame:
    """Synthèse par place, durées converties en minutes."""

    rows = []
    for space_id, summary in sorted(stats.per_space.items()):
        rows.append(
            {
                "place": space_id,
                "événements": summary.event_count,
                "observé (min)": round(summary.observed_seconds / 60.0, 1),
                "libre (min)": round(summary.status_seconds["free"] / 60.0, 1),
                "occupé (min)": round(summary.status_seconds["occupied"] / 60.0, 1),
                "incertain (min)": round(summary.status_seconds["uncertain"] / 60.0, 1),
                "indisponible (min)": round(summary.status_seconds["unavailable"] / 60.0, 1),
                "taux occupation (%)": None
                if summary.occupancy_rate is None
                else round(100.0 * summary.occupancy_rate, 1),
            }
        )
    return pd.DataFrame(rows)


def series_to_dataframe(series: Sequence[OccupancyBucket]) -> pd.DataFrame:
    """Série temporelle prête pour un graphique Streamlit."""

    return pd.DataFrame(
        [
            {
                "horodatage UTC": bucket.timestamp,
                "taux occupation (%)": None
                if bucket.occupancy_rate is None
                else round(100.0 * bucket.occupancy_rate, 1),
                "observé (min)": round(bucket.observed_seconds / 60.0, 1),
            }
            for bucket in series
        ]
    )


def alerts_to_dataframe(alerts: Sequence[Alert]) -> pd.DataFrame:
    """Tableau des alertes pour l'onglet de notifications."""

    return pd.DataFrame(
        [
            {
                "priorité": alert.priority,
                "code": alert.code,
                "message": alert.message,
                "places": ", ".join(alert.space_ids) if alert.space_ids else "-",
                "horodatage UTC": alert.timestamp.isoformat(),
            }
            for alert in alerts
        ],
        columns=["priorité", "code", "message", "places", "horodatage UTC"],
    )


def format_duration(seconds: float) -> str:
    """Format court pour les KPI (secondes -> h/min)."""

    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(seconds), 3600)
    minutes = remainder // 60
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min"


def status_counts_dict(results: Sequence[OccupancyResult]) -> dict[str, int]:
    """Compteurs par statut, y compris les statuts à zéro."""

    summary = summarize_results(results)
    return {
        "total": summary.total,
        "free": summary.free,
        "occupied": summary.occupied,
        "uncertain": summary.uncertain,
        "unavailable": summary.unavailable,
    }
