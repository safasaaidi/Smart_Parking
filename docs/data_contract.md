# Contrat de données entre modules

Contrat de départ à valider ensemble avant l'intégration finale.

## Place
```json
{
  "id": "P01",
  "polygon": [[x1, y1], [x2, y2], [x3, y3]],
  "available": true
}
```

## Résultat de détection
```json
{
  "space_id": "P01",
  "status": "free",
  "timestamp": "2026-01-01T10:00:00Z",
  "confidence": null,
  "metrics": {}
}
```

`confidence` reste facultatif tant qu'une méthode de confiance n'est pas définie. Ne pas inventer une confiance numérique à partir d'un seuil arbitraire.

## Convention image
Les coordonnées des polygones se rapportent à la résolution de référence indiquée dans le fichier de configuration. Toute mise à l'échelle doit être gérée explicitement.
