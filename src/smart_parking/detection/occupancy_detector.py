# M4 — Safa.
# Objectif : analyser chaque polygone et produire un OccupancyResult.
# Étapes prévues : masque de place, Canny/densité de contours,
# écart-type, différence à la référence vide, nettoyage morphologique,
# calibration des seuils et décision (free/occupied/uncertain/unavailable).

from smart_parking.common.models import OccupancyResult, Space

def detect_space_occupancy(frame_gray, empty_reference_gray, space: Space) -> OccupancyResult:
    raise NotImplementedError("M4 sera développé progressivement avec les tests.")
