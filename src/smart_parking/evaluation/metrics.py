"""Évaluation des prédictions d'occupation.

Le module ne fabrique jamais de performance : sans vérité terrain, les métriques
valent ``None`` et un message explicite est ajouté au rapport. Les données
synthétiques ne servent qu'aux tests et sont signalées comme telles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from smart_parking.common.models import OCCUPANCY_STATUSES, OccupancyStatus

MetricValue = float | None

_EVALUATED_STATUSES: tuple[OccupancyStatus, ...] = OCCUPANCY_STATUSES


class EvaluationDataError(ValueError):
    """Données d'évaluation absentes, dupliquées ou invalides."""


@dataclass(frozen=True)
class GroundTruthAnnotation:
    """État réel d'une place pour un cas d'évaluation."""

    space_id: str
    status: OccupancyStatus
    case_id: str | None = None


@dataclass(frozen=True)
class PredictionRecord:
    """Prédiction produite par M4 (ou une autre source) pour une place."""

    space_id: str
    status: OccupancyStatus
    case_id: str | None = None


@dataclass
class EvaluationReport:
    """Rapport complet, sérialisable et affichable."""

    labels: tuple[str, ...]
    confusion_matrix: dict[str, dict[str, int]]
    support: dict[str, int]
    predicted: dict[str, int]
    precision: dict[str, MetricValue]
    recall: dict[str, MetricValue]
    f1: dict[str, MetricValue]
    accuracy: MetricValue
    macro_f1: MetricValue
    weighted_f1: MetricValue
    sample_count: int
    matched_count: int
    ignored_count: int
    missing_predictions: tuple[str, ...] = ()
    unexpected_predictions: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def is_computable(self) -> bool:
        """Vrai si au moins un échantillon annoté a pu être évalué."""

        return self.sample_count > 0

    def to_dict(self) -> dict[str, Any]:
        """Version JSON-compatible du rapport."""

        return {
            "generated_at": self.generated_at.isoformat(),
            "labels": list(self.labels),
            "confusion_matrix": self.confusion_matrix,
            "support": self.support,
            "predicted": self.predicted,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "sample_count": self.sample_count,
            "matched_count": self.matched_count,
            "ignored_count": self.ignored_count,
            "missing_predictions": list(self.missing_predictions),
            "unexpected_predictions": list(self.unexpected_predictions),
            "notes": list(self.notes),
        }


def _key(annotation: GroundTruthAnnotation | PredictionRecord) -> str:
    return f"{annotation.case_id or ''}::{annotation.space_id}"


def _validate_annotation(
    annotation: GroundTruthAnnotation | PredictionRecord,
    *,
    kind: str,
    allowed_labels: Sequence[str],
) -> None:
    if not isinstance(annotation.space_id, str) or not annotation.space_id.strip():
        raise EvaluationDataError(f"{kind} : space_id doit être une chaîne non vide.")
    if annotation.status not in allowed_labels:
        raise EvaluationDataError(
            f"{kind} '{annotation.space_id}' : statut inconnu {annotation.status!r}. "
            f"Statuts autorisés : {', '.join(allowed_labels)}."
        )
    if annotation.case_id is not None and (
        not isinstance(annotation.case_id, str) or not annotation.case_id.strip()
    ):
        raise EvaluationDataError(f"{kind} : case_id doit être None ou une chaîne non vide.")


def _to_map(
    annotations: Iterable[GroundTruthAnnotation | PredictionRecord],
    *,
    kind: str,
    allowed_labels: Sequence[str],
) -> dict[str, GroundTruthAnnotation | PredictionRecord]:
    result: dict[str, GroundTruthAnnotation | PredictionRecord] = {}
    for annotation in annotations:
        _validate_annotation(annotation, kind=kind, allowed_labels=allowed_labels)
        key = _key(annotation)
        if key in result:
            raise EvaluationDataError(f"{kind} dupliqué pour {key}.")
        result[key] = annotation
    return result


def _safe_divide(numerator: float, denominator: float) -> MetricValue:
    return None if denominator == 0 else numerator / denominator


def evaluate_predictions(
    ground_truth: Sequence[GroundTruthAnnotation],
    predictions: Sequence[PredictionRecord],
    *,
    labels: Sequence[str] = _EVALUATED_STATUSES,
    ignore_statuses: Sequence[str] = (),
) -> EvaluationReport:
    """Calcule la matrice de confusion et les métriques par classe.

    - Les clés sont ``(case_id, space_id)`` ; ``case_id`` peut être ``None``.
    - Une prédiction manquante est comptée comme erreur (rappel) et signalée.
    - Une prédiction sans vérité terrain est signalée mais exclue des métriques.
    - ``ignore_statuses`` retire les échantillons dont la vérité **ou** la
      prédiction appartient aux statuts ignorés.
    """

    label_tuple = tuple(labels)
    if not label_tuple:
        raise EvaluationDataError("Au moins un label est requis.")
    if len(set(label_tuple)) != len(label_tuple):
        raise EvaluationDataError("Les labels doivent être uniques.")
    unknown_labels = [label for label in label_tuple if label not in _EVALUATED_STATUSES]
    if unknown_labels:
        raise EvaluationDataError(
            "Labels inconnus : " + ", ".join(unknown_labels)
        )
    ignored = set(ignore_statuses)
    unknown_ignored = ignored - set(_EVALUATED_STATUSES)
    if unknown_ignored:
        raise EvaluationDataError(
            "Statuts ignorés inconnus : " + ", ".join(sorted(unknown_ignored))
        )

    truth_map = _to_map(ground_truth, kind="Vérité terrain", allowed_labels=_EVALUATED_STATUSES)
    pred_map = _to_map(predictions, kind="Prédiction", allowed_labels=_EVALUATED_STATUSES)

    notes: list[str] = []
    if not truth_map:
        return _empty_report(
            label_tuple,
            notes=(
                "Aucune vérité terrain fournie : accuracy, precision, recall et F1 "
                "ne peuvent pas être calculés. Ajoutez des annotations.",
            ),
        )

    evaluated_keys: list[str] = []
    ignored_count = 0
    for key, annotation in truth_map.items():
        prediction = pred_map.get(key)
        if annotation.status in ignored or (
            prediction is not None and prediction.status in ignored
        ):
            ignored_count += 1
            continue
        evaluated_keys.append(key)

    if not evaluated_keys:
        return _empty_report(
            label_tuple,
            notes=(
                "Tous les échantillons ont été ignorés par ignore_statuses : "
                "aucune métrique calculable.",
            ),
            ignored_count=ignored_count,
        )

    missing = tuple(
        sorted(key for key in evaluated_keys if key not in pred_map)
    )
    unexpected = tuple(
        sorted(key for key in pred_map if key not in truth_map)
    )
    matched_keys = [key for key in evaluated_keys if key in pred_map]

    matrix = {
        true_label: {pred_label: 0 for pred_label in label_tuple}
        for true_label in label_tuple
    }
    support = {label: 0 for label in label_tuple}
    predicted = {label: 0 for label in label_tuple}
    correct = 0

    for key in evaluated_keys:
        true_status = truth_map[key].status
        if true_status not in label_tuple:
            continue
        support[true_status] += 1
        if key not in pred_map:
            continue
        pred_status = pred_map[key].status
        if pred_status not in label_tuple:
            continue
        predicted[pred_status] += 1
        matrix[true_status][pred_status] += 1
        if true_status == pred_status:
            correct += 1

    sample_count = sum(support.values())
    matched_count = sum(predicted.values())
    accuracy = _safe_divide(correct, sample_count)

    precision: dict[str, MetricValue] = {}
    recall: dict[str, MetricValue] = {}
    f1: dict[str, MetricValue] = {}
    for label in label_tuple:
        true_positive = matrix[label][label]
        pred_count = predicted[label]
        support_count = support[label]
        false_positive = pred_count - true_positive
        is_precision_defined = pred_count > 0
        is_recall_defined = support_count > 0
        precision[label] = (
            _safe_divide(true_positive, true_positive + false_positive)
            if is_precision_defined
            else None
        )
        recall[label] = (
            _safe_divide(true_positive, support_count) if is_recall_defined else None
        )

        p_value = precision[label]
        r_value = recall[label]
        if not is_recall_defined:
            f1[label] = None
        elif p_value is None:
            # Aucune prédiction positive pour cette classe réellement présente.
            f1[label] = 0.0
        elif p_value + r_value == 0:
            f1[label] = 0.0
        else:
            f1[label] = 2 * p_value * r_value / (p_value + r_value)

    supported_labels = [label for label in label_tuple if support[label] > 0]
    supported_f1 = [f1[label] for label in supported_labels if f1[label] is not None]
    macro_f1 = (
        sum(supported_f1) / len(supported_f1) if supported_f1 else None
    )
    weighted_numerator = sum(
        f1[label] * support[label]
        for label in supported_labels
        if f1[label] is not None
    )
    weighted_f1 = (
        _safe_divide(weighted_numerator, sum(support[label] for label in supported_labels))
        if supported_labels
        else None
    )

    for label in label_tuple:
        if support[label] == 0:
            notes.append(
                f"Aucun échantillon de vérité terrain pour '{label}' : "
                "rappel et F1 de cette classe non calculables (None)."
            )
        if predicted[label] == 0 and support[label] > 0:
            notes.append(
                f"Aucune prédiction positive pour '{label}' alors qu'il existe "
                f"{support[label]} échantillon(s) : precision non calculable, F1=0."
            )
    if missing:
        notes.append(
            f"{len(missing)} prédiction(s) manquante(s) comptée(s) comme erreurs : "
            + ", ".join(missing[:5])
            + ("..." if len(missing) > 5 else "")
        )
    if unexpected:
        notes.append(
            f"{len(unexpected)} prédiction(s) sans vérité terrain exclue(s) des "
            "métriques : " + ", ".join(unexpected[:5])
            + ("..." if len(unexpected) > 5 else "")
        )
    if ignored_count:
        notes.append(f"{ignored_count} échantillon(s) ignoré(s) via ignore_statuses.")

    return EvaluationReport(
        labels=label_tuple,
        confusion_matrix=matrix,
        support=support,
        predicted=predicted,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        sample_count=sample_count,
        matched_count=matched_count,
        ignored_count=ignored_count,
        missing_predictions=missing,
        unexpected_predictions=unexpected,
        notes=tuple(notes),
    )


def _empty_report(
    labels: Sequence[str],
    *,
    notes: tuple[str, ...],
    ignored_count: int = 0,
) -> EvaluationReport:
    return EvaluationReport(
        labels=tuple(labels),
        confusion_matrix={label: {other: 0 for other in labels} for label in labels},
        support={label: 0 for label in labels},
        predicted={label: 0 for label in labels},
        precision={label: None for label in labels},
        recall={label: None for label in labels},
        f1={label: None for label in labels},
        accuracy=None,
        macro_f1=None,
        weighted_f1=None,
        sample_count=0,
        matched_count=0,
        ignored_count=ignored_count,
        notes=notes,
    )


def _format_metric(value: MetricValue) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_report(report: EvaluationReport) -> str:
    """Rapport texte lisible pour la console ou la documentation."""

    lines = [
        "Rapport d'évaluation de l'occupation",
        "=" * 38,
        f"Échantillons annotés évalués : {report.sample_count}",
        f"Prédictions appariées          : {report.matched_count}",
        f"Prédictions manquantes         : {len(report.missing_predictions)}",
        f"Prédictions sans vérité       : {len(report.unexpected_predictions)}",
        f"Accuracy                       : {_format_metric(report.accuracy)}",
        f"Macro F1                       : {_format_metric(report.macro_f1)}",
        f"Weighted F1                    : {_format_metric(report.weighted_f1)}",
        "",
        "Par classe :",
    ]
    for label in report.labels:
        lines.append(
            f"  {label:12s} support={report.support[label]:3d} "
            f"precision={_format_metric(report.precision[label])} "
            f"recall={_format_metric(report.recall[label])} "
            f"f1={_format_metric(report.f1[label])}"
        )
    lines.append("")
    lines.append("Matrice de confusion (lignes = vérité, colonnes = prédiction) :")
    header = " " * 14 + "".join(f"{label:>12s}" for label in report.labels)
    lines.append(header)
    for true_label in report.labels:
        row = "".join(
            f"{report.confusion_matrix[true_label][pred_label]:>12d}"
            for pred_label in report.labels
        )
        lines.append(f"{true_label:>14s}{row}")
    if report.notes:
        lines.append("")
        lines.append("Notes :")
        lines.extend(f"  - {note}" for note in report.notes)
    return "\n".join(lines)
