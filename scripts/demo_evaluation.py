"""Évaluation de démonstration de M4 sur les images d'expérimentation locales.

Ce script ne prétend pas mesurer la performance réelle du détecteur : il montre
le fonctionnement de la chaîne d'évaluation sur trois images du dépôt et six
annotations de démonstration. Les fichiers sont locaux et ignorés par Git.

Exemple PowerShell depuis la racine du dépôt :

    .venv\\Scripts\\python.exe scripts\\demo_evaluation.py --output reports\\demo_evaluation.json

Les images disponibles sont :
- ``data/outputs/reference_vide.png`` : référence vide, deux places libres ;
- ``data/outputs/seule_rouge_occupee.png`` : place rouge occupée, bleue libre ;
- ``data/outputs/places_occupees.png`` : deux places occupées.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from smart_parking.dashboard.sources import load_spaces_config  # noqa: E402
from smart_parking.evaluation import (  # noqa: E402
    EvaluationCase,
    EvaluationDataError,
    EvaluationDataset,
    evaluate_detector_dataset,
    format_report,
)

_DEMO_DESCRIPTION = (
    "DÉMONSTRATION — 3 images d'expérimentation locales et 6 annotations de "
    "démonstration. Ce n'est pas une validation sur un parking réel, pas un "
    "jeu de test représentatif et pas une mesure de performance en production."
)


def build_demo_dataset(root: str | Path = _ROOT) -> EvaluationDataset:
    """Construit le dataset de démonstration à partir des fichiers locaux.

    Les chemins et les libellés sont explicites. Si un fichier manque, une
    erreur actionnable est levée au lieu de fabriquer des données.
    """

    base = Path(root).resolve()
    config_path = base / "config" / "parking_spaces.demo.json"
    reference_path = base / "data" / "outputs" / "reference_vide.png"
    one_occupied_path = base / "data" / "outputs" / "seule_rouge_occupee.png"
    two_occupied_path = base / "data" / "outputs" / "places_occupees.png"

    missing = [
        str(path)
        for path in (config_path, reference_path, one_occupied_path, two_occupied_path)
        if not path.is_file()
    ]
    if missing:
        raise EvaluationDataError(
            "Fichiers de démonstration absents : "
            + ", ".join(missing)
            + ". Les données locales ne sont pas versionnées ; utilisez vos "
            "propres images annotées via un dataset JSON."
        )

    config = load_spaces_config(config_path)
    cases = (
        EvaluationCase(
            case_id="reference_vide",
            reference_path=reference_path,
            image_path=reference_path,
            spaces=config.spaces,
            ground_truth={"P01": "free", "P02": "free"},
            polygon_reference_size=config.image_size,
        ),
        EvaluationCase(
            case_id="une_place_occupee",
            reference_path=reference_path,
            image_path=one_occupied_path,
            spaces=config.spaces,
            ground_truth={"P01": "occupied", "P02": "free"},
            polygon_reference_size=config.image_size,
        ),
        EvaluationCase(
            case_id="deux_places_occupees",
            reference_path=reference_path,
            image_path=two_occupied_path,
            spaces=config.spaces,
            ground_truth={"P01": "occupied", "P02": "occupied"},
            polygon_reference_size=config.image_size,
        ),
    )
    return EvaluationDataset(
        name="demonstration_experimentations_locales",
        cases=cases,
        description=_DEMO_DESCRIPTION,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Évalue M4 sur les images d'expérimentation locales. "
            "Résultats de démonstration uniquement."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Fichier JSON où écrire le rapport (facultatif).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=_ROOT,
        help="Racine du dépôt (par défaut : dossier parent du script).",
    )
    args = parser.parse_args(argv)

    try:
        dataset = build_demo_dataset(args.root)
        report = evaluate_detector_dataset(dataset)
    except EvaluationDataError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2

    print(format_report(report))
    print()
    print(
        "AVERTISSEMENT : ces métriques portent sur 3 images d'expérimentation et "
        "6 annotations de démonstration. Elles ne mesurent pas la performance "
        "sur un parking réel et ne remplacent pas un jeu de test annoté."
    )

    if args.output is not None:
        output_path = args.output.expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": dataset.name,
            "description": dataset.description,
            "report": report.to_dict(),
        }
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Rapport JSON écrit : {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
