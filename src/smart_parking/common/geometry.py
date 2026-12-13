"""Validation et mise à l'échelle explicite des polygones des places."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Sequence

Point = tuple[int, int]
Size = tuple[int, int]


class PolygonError(ValueError):
    """Polygone absent, mal formé, hors image ou d'aire nulle."""


def _as_point(value: object, index: int) -> Point:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
        raise PolygonError(f"Le point {index} n'est pas une paire (x, y).")
    if len(value) != 2:  # type: ignore[arg-type]
        raise PolygonError(f"Le point {index} doit contenir exactement deux coordonnées.")
    x, y = value  # type: ignore[misc]
    if isinstance(x, bool) or isinstance(y, bool):
        raise PolygonError(f"Le point {index} contient un booléen au lieu d'un entier.")
    if not isinstance(x, Integral) or not isinstance(y, Integral):
        raise PolygonError(
            f"Le point {index} doit contenir des entiers, reçu {x!r}, {y!r}. "
            "Une coordonnée flottante doit être arrondie explicitement avant validation."
        )
    return int(x), int(y)


def normalize_polygon(polygon: Sequence[Sequence[Real]] | None) -> list[Point]:
    """Convertit et valide la structure d'un polygone (sans contrôle d'image)."""

    if polygon is None:
        raise PolygonError("Le polygone est absent (None).")
    try:
        points = list(polygon)
    except TypeError as exc:
        raise PolygonError("Le polygone doit être une séquence de points.") from exc
    if len(points) < 3:
        raise PolygonError("Un polygone doit contenir au moins 3 points.")
    normalized = [_as_point(point, index) for index, point in enumerate(points)]
    if polygon_area(normalized) <= 0:
        raise PolygonError("Le polygone a une aire nulle (points alignés ou confondus).")
    return normalized


def polygon_area(polygon: Sequence[Sequence[Real]]) -> float:
    """Aire d'un polygone par la formule du lacet (shoelace)."""

    points = list(polygon)
    if len(points) < 3:
        return 0.0
    area = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        area += float(x1) * float(y2) - float(x2) * float(y1)
    return abs(area) / 2.0


def image_size_from_shape(image_shape: Sequence[int]) -> Size:
    """Retourne ``(largeur, hauteur)`` depuis ``image.shape``."""

    if len(image_shape) < 2:
        raise PolygonError("Forme d'image invalide : au moins deux dimensions sont requises.")
    height, width = int(image_shape[0]), int(image_shape[1])
    if width <= 0 or height <= 0:
        raise PolygonError(f"Dimensions d'image invalides : {width}x{height}.")
    return width, height


def validate_polygon(
    polygon: Sequence[Sequence[Real]] | None,
    image_shape: Sequence[int] | None = None,
    *,
    min_area: float = 1.0,
    require_inside: bool = True,
) -> list[Point]:
    """Valide un polygone et, si fourni, son appartenance à l'image.

    ``image_shape`` suit la convention NumPy/OpenCV ``(hauteur, largeur[, canaux])``.
    """

    points = normalize_polygon(polygon)
    if polygon_area(points) < float(min_area):
        raise PolygonError(
            f"Le polygone est trop petit ({polygon_area(points):.2f} px², "
            f"minimum {float(min_area):.2f})."
        )

    if image_shape is not None:
        width, height = image_size_from_shape(image_shape)
        if require_inside:
            outside = [
                point
                for point in points
                if point[0] < 0 or point[0] >= width or point[1] < 0 or point[1] >= height
            ]
            if outside:
                raise PolygonError(
                    "Polygone hors image : "
                    f"{outside[:3]} pour une image de {width}x{height}. "
                    "Fournissez polygon_reference_size pour une mise à l'échelle explicite."
                )
    return points


def scale_polygon(
    polygon: Sequence[Sequence[Real]],
    source_size: Size,
    target_size: Size,
) -> list[Point]:
    """Met un polygone à l'échelle entre deux résolutions ``(largeur, hauteur)``.

    La fonction refuse les tailles invalides et arrondit chaque coordonnée, puis
    la borne à l'image cible. Le résultat est revalidé (aire non nulle).
    """

    points = normalize_polygon(polygon)
    source_width, source_height = (float(source_size[0]), float(source_size[1]))
    target_width, target_height = (int(target_size[0]), int(target_size[1]))
    if source_width <= 0 or source_height <= 0:
        raise PolygonError("La résolution source doit être strictement positive.")
    if target_width <= 0 or target_height <= 0:
        raise PolygonError("La résolution cible doit être strictement positive.")

    scale_x = target_width / source_width
    scale_y = target_height / source_height
    scaled = [
        (
            min(max(round(x * scale_x), 0), target_width - 1),
            min(max(round(y * scale_y), 0), target_height - 1),
        )
        for x, y in points
    ]
    if polygon_area(scaled) <= 0:
        raise PolygonError(
            "La mise à l'échelle produit un polygone d'aire nulle "
            f"({source_size} -> {target_size})."
        )
    return scaled
