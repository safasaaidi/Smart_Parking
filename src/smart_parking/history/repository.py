"""M6 — persistance SQLite et lectures de l'historique d'occupation.

Justification de SQLite :
- stockage local sans serveur, adapté à un projet universitaire ;
- fichier unique, transactions ACID et requêtes SQL indexées ;
- bibliothèque standard Python (aucune dépendance supplémentaire) ;
- compatible avec un redémarrage de Streamlit, contrairement à une liste en
  mémoire.

Le dépôt enregistre les **changements utiles** : par défaut, un résultat de même
statut que le dernier événement connu d'une place est ignoré. Un
``dedupe_window_seconds`` permet de forcer un snapshot périodique si nécessaire.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, time, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from smart_parking.common.models import (
    OCCUPANCY_STATUSES,
    OccupancyResult,
    OccupancyStatus,
)
from smart_parking.history.statistics import (
    OccupancyBucket,
    OccupancyTrend,
    ParkingStatistics,
    StatisticsError,
    compute_occupancy_series,
    compute_parking_statistics,
    compute_trend,
    normalize_period,
)

SCHEMA_VERSION = 1


class HistoryError(RuntimeError):
    """Erreur de base du module d'historique."""


class HistoryValidationError(HistoryError, ValueError):
    """Résultat, période ou paramètre invalide avant écriture/lecture."""


class HistoryStorageError(HistoryError):
    """Erreur SQLite, fichier inaccessible ou donnée stockée corrompue."""


def _as_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise HistoryValidationError(f"{field_name} doit être un datetime.")
    if value.tzinfo is None:
        # Convention explicite : un timestamp naïf est interprété comme UTC.
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _to_iso(value: datetime) -> str:
    return _as_utc(value, "timestamp").isoformat(timespec="microseconds")


def _from_iso(value: str) -> datetime:
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise HistoryStorageError(f"Timestamp stocké invalide : {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Type non sérialisable en JSON : {type(value).__name__}")


def _serialize_metrics(metrics: dict[str, Any]) -> str:
    if not isinstance(metrics, dict):
        raise HistoryValidationError("metrics doit être un dictionnaire.")
    try:
        return json.dumps(
            metrics,
            ensure_ascii=False,
            sort_keys=True,
            default=_json_default,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise HistoryValidationError(f"metrics n'est pas sérialisable en JSON : {exc}") from exc


def _deserialize_metrics(raw: str, event_id: int) -> dict[str, Any]:
    try:
        metrics = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HistoryStorageError(
            f"Métriques JSON corrompues pour l'événement {event_id}."
        ) from exc
    if not isinstance(metrics, dict):
        raise HistoryStorageError(
            f"Métriques non objets pour l'événement {event_id}."
        )
    return metrics


class HistoryRepository:
    """Dépôt SQLite pour les résultats M4.

    Le constructeur crée le fichier et le schéma si nécessaire. Chaque opération
    ouvre une connexion courte, ce qui évite de partager une connexion SQLite
    entre les reruns Streamlit.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_seconds: float = 5.0,
    ) -> None:
        if isinstance(db_path, (str, bytes)) and str(db_path) in (":memory:", ""):
            raise HistoryValidationError(
                "Utilisez un fichier SQLite (par exemple data/outputs/history.db), "
                "pas une base ':memory:' avec des connexions par opération."
            )
        if not isinstance(db_path, (str, Path)):
            raise HistoryValidationError("db_path doit être un chemin.")
        if busy_timeout_seconds <= 0:
            raise HistoryValidationError("busy_timeout_seconds doit être positif.")
        self._busy_timeout_ms = int(float(busy_timeout_seconds) * 1000)
        self.db_path = Path(db_path).expanduser()
        try:
            if self.db_path.exists() and self.db_path.is_dir():
                raise HistoryValidationError(f"db_path est un dossier : {self.db_path}")
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HistoryStorageError(
                f"Impossible de créer le dossier de la base : {self.db_path.parent}"
            ) from exc
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        try:
            connection = sqlite3.connect(
                str(self.db_path),
                timeout=self._busy_timeout_ms / 1000.0,
            )
        except sqlite3.Error as exc:
            raise HistoryStorageError(
                f"Impossible d'ouvrir la base SQLite : {self.db_path}"
            ) from exc
        connection.row_factory = sqlite3.Row
        try:
            connection.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except sqlite3.Error as exc:
            connection.rollback()
            raise HistoryStorageError(f"Erreur SQLite : {exc}") from exc
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        try:
            with self._connection() as connection:
                try:
                    connection.execute("PRAGMA journal_mode = WAL")
                except sqlite3.Error:
                    # Certains systèmes de fichiers ne supportent pas WAL :
                    # le mode journal par défaut reste utilisable.
                    pass
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS detection_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        space_id TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (
                            status IN ('free', 'occupied', 'uncertain', 'unavailable')
                        ),
                        timestamp_utc TEXT NOT NULL,
                        confidence REAL,
                        metrics_json TEXT NOT NULL DEFAULT '{}',
                        created_at_utc TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_events_space_time
                        ON detection_events (space_id, timestamp_utc, id);
                    CREATE INDEX IF NOT EXISTS idx_events_time
                        ON detection_events (timestamp_utc, id);
                    """
                )
                version = int(
                    connection.execute("PRAGMA user_version").fetchone()[0]
                )
                if version > SCHEMA_VERSION:
                    raise HistoryStorageError(
                        f"Base créée par une version plus récente "
                        f"(schéma {version} > {SCHEMA_VERSION})."
                    )
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except HistoryStorageError:
            raise
        except sqlite3.Error as exc:
            raise HistoryStorageError(
                f"Impossible d'initialiser le schéma SQLite : {exc}"
            ) from exc

    # ------------------------------------------------------------------ writes
    def record(
        self,
        result: OccupancyResult,
        *,
        deduplicate: bool = True,
        dedupe_window_seconds: float | None = None,
        force: bool = False,
    ) -> int | None:
        """Enregistre un résultat et retourne l'id SQLite (ou ``None`` si ignoré).

        - ``deduplicate=True`` : ignore un résultat dont le statut est identique
          au dernier statut enregistré pour la place.
        - ``dedupe_window_seconds=None`` : l'ignorance dure tant que le statut
          ne change pas. Avec une valeur, un snapshot est réenregistré après ce
          délai même si le statut est identique.
        - ``force=True`` : insère toujours l'événement.
        """

        normalized = self._validate_result(result)
        if dedupe_window_seconds is not None:
            if (
                isinstance(dedupe_window_seconds, bool)
                or not isinstance(dedupe_window_seconds, Real)
                or dedupe_window_seconds < 0
            ):
                raise HistoryValidationError(
                    "dedupe_window_seconds doit être un nombre positif ou nul."
                )
            dedupe_window_seconds = float(dedupe_window_seconds)

        with self._connection() as connection:
            if deduplicate and not force:
                latest_row = connection.execute(
                    """
                    SELECT status, timestamp_utc
                    FROM detection_events
                    WHERE space_id = ?
                    ORDER BY timestamp_utc DESC, id DESC
                    LIMIT 1
                    """,
                    (normalized.space_id,),
                ).fetchone()
                if latest_row is not None and latest_row["status"] == normalized.status:
                    if dedupe_window_seconds is None:
                        return None
                    latest_time = _from_iso(latest_row["timestamp_utc"])
                    elapsed = (normalized.timestamp - latest_time).total_seconds()
                    if elapsed < dedupe_window_seconds:
                        return None

            cursor = connection.execute(
                """
                INSERT INTO detection_events
                    (space_id, status, timestamp_utc, confidence, metrics_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized.space_id,
                    normalized.status,
                    _to_iso(normalized.timestamp),
                    normalized.confidence,
                    _serialize_metrics(normalized.metrics),
                    _to_iso(datetime.now(timezone.utc)),
                ),
            )
            return int(cursor.lastrowid)

    def record_many(
        self,
        results: Sequence[OccupancyResult],
        *,
        deduplicate: bool = True,
        dedupe_window_seconds: float | None = None,
        force: bool = False,
    ) -> list[int | None]:
        """Enregistre plusieurs résultats dans l'ordre fourni."""

        if isinstance(results, (str, bytes)) or not hasattr(results, "__iter__"):
            raise HistoryValidationError("results doit être une séquence de OccupancyResult.")
        return [
            self.record(
                result,
                deduplicate=deduplicate,
                dedupe_window_seconds=dedupe_window_seconds,
                force=force,
            )
            for result in results
        ]

    def _validate_result(self, result: OccupancyResult) -> OccupancyResult:
        if not isinstance(result, OccupancyResult):
            raise HistoryValidationError(
                f"result doit être un OccupancyResult, reçu {type(result).__name__}."
            )
        if not isinstance(result.space_id, str) or not result.space_id.strip():
            raise HistoryValidationError("space_id doit être une chaîne non vide.")
        if result.status not in OCCUPANCY_STATUSES:
            raise HistoryValidationError(f"Statut invalide : {result.status!r}.")
        timestamp = _as_utc(result.timestamp, "result.timestamp")
        if result.confidence is not None:
            if (
                isinstance(result.confidence, bool)
                or not isinstance(result.confidence, Real)
                or not 0.0 <= float(result.confidence) <= 1.0
            ):
                raise HistoryValidationError("confidence doit être None ou dans [0, 1].")
        if not isinstance(result.metrics, dict):
            raise HistoryValidationError("metrics doit être un dictionnaire.")
        # Copie normalisée : ne modifie pas l'objet de l'appelant.
        return OccupancyResult(
            space_id=result.space_id,
            status=result.status,
            timestamp=timestamp,
            confidence=None if result.confidence is None else float(result.confidence),
            metrics=dict(result.metrics),
        )

    # ------------------------------------------------------------------- reads
    def get_history(
        self,
        *,
        space_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        statuses: Sequence[OccupancyStatus] | None = None,
        limit: int | None = None,
        ascending: bool = True,
    ) -> list[OccupancyResult]:
        """Lit l'historique, avec filtres optionnels.

        ``start`` est inclus et ``end`` est exclu. Les timestamps naïfs sont
        interprétés comme UTC.
        """

        if space_id is not None and (
            not isinstance(space_id, str) or not space_id.strip()
        ):
            raise HistoryValidationError("space_id doit être une chaîne non vide.")
        if start is not None:
            start = _as_utc(start, "start")
        if end is not None:
            end = _as_utc(end, "end")
        if start is not None and end is not None and end < start:
            raise HistoryValidationError("end doit être >= start.")
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise HistoryValidationError("limit doit être un entier >= 1.")
        if statuses is not None:
            statuses = tuple(statuses)
            unknown = [status for status in statuses if status not in OCCUPANCY_STATUSES]
            if unknown:
                raise HistoryValidationError(
                    "Statuts inconnus : " + ", ".join(map(str, unknown))
                )
            if not statuses:
                return []

        clauses: list[str] = []
        params: list[Any] = []
        if space_id is not None:
            clauses.append("space_id = ?")
            params.append(space_id)
        if start is not None:
            clauses.append("timestamp_utc >= ?")
            params.append(_to_iso(start))
        if end is not None:
            clauses.append("timestamp_utc < ?")
            params.append(_to_iso(end))
        if statuses is not None:
            placeholders = ", ".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(statuses)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        order = "ASC" if ascending else "DESC"
        sql = (
            "SELECT * FROM detection_events"
            f"{where} ORDER BY timestamp_utc {order}, id {order}"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with self._connection() as connection:
            rows = connection.execute(sql, tuple(params)).fetchall()
        return [self._row_to_result(row) for row in rows]

    def get_latest_result(self, space_id: str) -> OccupancyResult | None:
        """Dernier résultat d'une place, ou ``None`` si aucun événement."""

        if not isinstance(space_id, str) or not space_id.strip():
            raise HistoryValidationError("space_id doit être une chaîne non vide.")
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM detection_events
                WHERE space_id = ?
                ORDER BY timestamp_utc DESC, id DESC
                LIMIT 1
                """,
                (space_id,),
            ).fetchone()
        return None if row is None else self._row_to_result(row)

    def get_current_results(self) -> dict[str, OccupancyResult]:
        """Dernier résultat connu pour chaque place, trié par identifiant."""

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM (
                    SELECT e.*,
                           ROW_NUMBER() OVER (
                               PARTITION BY space_id
                               ORDER BY timestamp_utc DESC, id DESC
                           ) AS row_number
                    FROM detection_events e
                )
                WHERE row_number = 1
                ORDER BY space_id ASC
                """
            ).fetchall()
        return {row["space_id"]: self._row_to_result(row) for row in rows}

    def get_status_counts(self) -> dict[str, int]:
        """Compteurs du dernier état connu de chaque place."""

        counts = {status: 0 for status in OCCUPANCY_STATUSES}
        for result in self.get_current_results().values():
            counts[result.status] += 1
        return counts

    def count_events(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        space_id: str | None = None,
    ) -> int:
        """Nombre d'événements sur ``[start, end)``."""

        filters: list[str] = []
        params: list[Any] = []
        if space_id is not None:
            if not isinstance(space_id, str) or not space_id.strip():
                raise HistoryValidationError("space_id doit être une chaîne non vide.")
            filters.append("space_id = ?")
            params.append(space_id)
        if start is not None:
            filters.append("timestamp_utc >= ?")
            params.append(_to_iso(_as_utc(start, "start")))
        if end is not None:
            filters.append("timestamp_utc < ?")
            params.append(_to_iso(_as_utc(end, "end")))
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS total FROM detection_events{where}",
                tuple(params),
            ).fetchone()
        return int(row["total"])

    def get_statistics(
        self,
        start: datetime,
        end: datetime,
        *,
        spaces: Sequence[str] | None = None,
    ) -> ParkingStatistics:
        """Statistiques temporelles sur ``[start, end)``."""

        try:
            start_utc, end_utc = normalize_period(start, end)
        except StatisticsError as exc:
            raise HistoryValidationError(str(exc)) from exc
        events_by_space = self._events_until(end_utc, spaces=spaces)
        return compute_parking_statistics(events_by_space, start_utc, end_utc)

    def get_occupancy_series(
        self,
        start: datetime,
        end: datetime,
        *,
        bucket_seconds: float = 3600.0,
        max_buckets: int = 2000,
        spaces: Sequence[str] | None = None,
    ) -> list[OccupancyBucket]:
        """Série temporelle du taux d'occupation pour le dashboard."""

        try:
            start_utc, end_utc = normalize_period(start, end)
            events_by_space = self._events_until(end_utc, spaces=spaces)
            return compute_occupancy_series(
                events_by_space,
                start_utc,
                end_utc,
                bucket_seconds=bucket_seconds,
                max_buckets=max_buckets,
            )
        except StatisticsError as exc:
            raise HistoryValidationError(str(exc)) from exc

    def get_trend(
        self,
        start: datetime,
        end: datetime,
        *,
        bucket_seconds: float = 3600.0,
        max_buckets: int = 2000,
        min_change_per_hour: float = 0.05,
    ) -> OccupancyTrend:
        """Tendance d'occupation sur une période (pente par heure)."""

        series = self.get_occupancy_series(
            start,
            end,
            bucket_seconds=bucket_seconds,
            max_buckets=max_buckets,
        )
        return compute_trend(series, min_change_per_hour=min_change_per_hour)

    def _events_until(
        self,
        end: datetime,
        *,
        spaces: Sequence[str] | None = None,
    ) -> dict[str, list[OccupancyResult]]:
        """Charge les événements ``<= end``, y compris ceux avant la période.

        Les événements antérieurs au début de période sont nécessaires pour
        connaître l'état initial de chaque place.
        """

        clauses = ["timestamp_utc <= ?"]
        params: list[Any] = [_to_iso(end)]
        if spaces is not None:
            spaces = tuple(spaces)
            if not spaces:
                return {}
            for space_id in spaces:
                if not isinstance(space_id, str) or not space_id.strip():
                    raise HistoryValidationError(
                        "spaces doit contenir des identifiants non vides."
                    )
            placeholders = ", ".join("?" for _ in spaces)
            clauses.append(f"space_id IN ({placeholders})")
            params.extend(spaces)
        sql = (
            "SELECT * FROM detection_events WHERE "
            + " AND ".join(clauses)
            + " ORDER BY space_id ASC, timestamp_utc ASC, id ASC"
        )
        with self._connection() as connection:
            rows = connection.execute(sql, tuple(params)).fetchall()
        grouped: dict[str, list[OccupancyResult]] = {}
        for row in rows:
            result = self._row_to_result(row)
            grouped.setdefault(result.space_id, []).append(result)
        return grouped

    def _row_to_result(self, row: sqlite3.Row) -> OccupancyResult:
        event_id = int(row["id"])
        status = row["status"]
        if status not in OCCUPANCY_STATUSES:
            raise HistoryStorageError(
                f"Statut inconnu dans la base pour l'événement {event_id} : {status!r}"
            )
        confidence = row["confidence"]
        return OccupancyResult(
            space_id=row["space_id"],
            status=status,
            timestamp=_from_iso(row["timestamp_utc"]),
            confidence=None if confidence is None else float(confidence),
            metrics=_deserialize_metrics(row["metrics_json"], event_id),
        )
