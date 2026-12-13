"""Démonstration M1 → M2 → M3 → M4 sur la vidéo locale.

Ce script illustre le pipeline complet avec les fichiers d'expérimentation du
dépôt. Il ne mesure pas une performance et ne remplace pas une calibration. La
vidéo et les images sont locales et ignorées par Git ; si elles sont absentes,
le script s'arrête avec un message explicite.

Exemple PowerShell :

    .venv\\Scripts\\python.exe scripts\\demo_pipeline.py --timestamp-ms 6000

Sortie JSON facultative :

    .venv\\Scripts\\python.exe scripts\\demo_pipeline.py ^
        --timestamp-ms 6000 --output reports\\demo_pipeline.json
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

import cv2  # noqa: E402

from smart_parking.dashboard import annotate_parking  # noqa: E402
from smart_parking.detection import DetectorConfig, detect_all_spaces  # noqa: E402
from smart_parking.pipeline import PipelineError, VideoSnapshotProvider  # noqa: E402
from smart_parking.preprocessing import PreprocessConfig  # noqa: E402
from smart_parking.shadows import ShadowConfig  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline M1-M3 déterministe sur une frame de la vidéo locale. "
            "Résultats de démonstration uniquement."
        )
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=_ROOT / "data" / "raw" / "parking_mouvements.mp4",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "config" / "parking_spaces.demo.json",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=_ROOT / "data" / "outputs" / "reference_vide.png",
        help="Image de référence vide couleur.",
    )
    parser.add_argument("--timestamp-ms", type=float, default=6000.0)
    parser.add_argument("--frame-index", type=int, default=None)
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="Active M7 (suppression des ombres) avant M3.",
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Désactive CLAHE dans M3.",
    )
    parser.add_argument(
        "--annotated",
        type=Path,
        help="Chemin PNG facultatif pour l'image annotée.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Chemin JSON facultatif pour les résultats.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    missing = [
        str(path)
        for path in (args.video, args.config, args.reference)
        if not path.is_file()
    ]
    if missing:
        print(
            "ERREUR : fichiers locaux absents : " + ", ".join(missing) + ". "
            "La démonstration nécessite la vidéo et les images d'expérimentation "
            "non versionnées.",
            file=sys.stderr,
        )
        return 2

    preprocess = PreprocessConfig(use_clahe=not args.no_clahe)
    shadow_config = ShadowConfig() if args.shadow else None

    try:
        provider = VideoSnapshotProvider(
            args.video,
            args.config,
            reference_path=args.reference,
            frame_index=0 if args.frame_index is None else args.frame_index,
            frame_timestamp_ms=None if args.frame_index is not None else args.timestamp_ms,
            preprocess_config=preprocess,
            shadow_config=shadow_config,
        )
        snapshot = provider.load_snapshot()
        results = detect_all_spaces(
            snapshot.frame_gray,
            snapshot.reference_gray,
            snapshot.spaces,
            DetectorConfig(),
            polygon_reference_size=snapshot.polygon_reference_size,
            continue_on_error=True,
        )
    except (PipelineError, ValueError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1

    print("DÉMONSTRATION — pipeline M1 -> M2 -> M3 -> M4")
    print(f"Source  : {snapshot.source_label}")
    print(f"Frame   : {snapshot.frame_gray.shape[1]}x{snapshot.frame_gray.shape[0]}")
    print(f"Places  : {len(snapshot.spaces)}")
    print()
    for result in results:
        metrics = result.metrics
        print(
            f"  {result.space_id} : {result.status:<10} "
            f"ratio_changé={float(metrics.get('diff_changed_ratio', 0.0)):.3f} "
            f"diff_moy={float(metrics.get('diff_mean', 0.0)):.2f} "
            f"écart_type={float(metrics.get('std_intensity', 0.0)):.2f}"
        )
        if metrics.get("reason"):
            print(f"    raison : {metrics['reason']}")
    print()
    print(
        "AVERTISSEMENT : ce résultat porte sur une frame d'expérimentation. "
        "Il ne mesure pas la performance du détecteur sur un parking réel."
    )

    if args.annotated is not None:
        annotated = annotate_parking(
            snapshot.frame_gray,
            snapshot.spaces,
            results,
            polygon_reference_size=snapshot.polygon_reference_size,
        )
        args.annotated.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.annotated), annotated):
            print(f"ERREUR : impossible d'écrire {args.annotated}", file=sys.stderr)
            return 1
        print(f"Image annotée : {args.annotated}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "label": "DÉMONSTRATION — non représentatif d'une performance réelle",
            "source": snapshot.source_label,
            "metadata": snapshot.metadata,
            "detector": {
                "polygon_reference_size": list(snapshot.polygon_reference_size or []),
                "confidence_note": (
                    "confidence=None : aucune calibration sur données annotées."
                ),
            },
            "results": [result.to_contract_dict() for result in results],
        }
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Rapport JSON : {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
