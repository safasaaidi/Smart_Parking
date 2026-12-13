"""Évaluation de M4 : annotations, matrice de confusion et métriques."""

from smart_parking.evaluation.dataset import (
    EvaluationCase,
    EvaluationDataset,
    evaluate_dataset_file,
    evaluate_detector_dataset,
    load_case_frame,
    load_case_reference,
)
from smart_parking.evaluation.metrics import (
    EvaluationDataError,
    EvaluationReport,
    GroundTruthAnnotation,
    PredictionRecord,
    evaluate_predictions,
    format_report,
)

__all__ = [
    "EvaluationCase",
    "EvaluationDataError",
    "EvaluationDataset",
    "EvaluationReport",
    "GroundTruthAnnotation",
    "PredictionRecord",
    "evaluate_dataset_file",
    "evaluate_detector_dataset",
    "evaluate_predictions",
    "format_report",
    "load_case_frame",
    "load_case_reference",
]
