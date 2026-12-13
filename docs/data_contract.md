# Contrat de données entre modules

Les champs existants sont conservés pour rester compatibles avec les modules
M1/M2/M3/M7/M8/M10. Toute évolution doit être discutée avec l'autre membre.

## Place

```json
{
  "id": "P01",
  "polygon": [[x1, y1], [x2, y2], [x3, y3]],
  "available": true
}
```

Un fichier de places peut préciser la résolution de référence :

```json
{
  "camera_id": "camera_01",
  "image_width": 1712,
  "image_height": 918,
  "spaces": [
    {
      "id": "P01",
      "polygon": [[514, 587], [687, 585], [652, 815], [460, 819]],
      "available": true
    }
  ],
  "_note": "Décrire la source et la date de calibration."
}
```

- `space_id` est l'identifiant stable utilisé par tous les modules.
- `polygon` contient au moins 3 points entiers, dans la résolution de référence.
- `available=False` signifie que la place est fermée ou inutilisable.
- Les coordonnées ne doivent pas être mises à l'échelle implicitement.

## Résultat de détection

```json
{
  "space_id": "P01",
  "status": "free",
  "timestamp": "2026-01-01T10:00:00+00:00",
  "confidence": null,
  "metrics": {}
}
```

### Statuts

- `free` : place libre ;
- `occupied` : place occupée ;
- `uncertain` : décision non fiable ;
- `unavailable` : place indisponible.

### Horodatage

`timestamp` est un datetime avec fuseau, normalisé en UTC par M6. En JSON, il est
sérialisé au format ISO 8601. Un timestamp naïf est interprété comme UTC par les
modules de persistance et d'alertes.

### Confiance

`confidence` reste facultatif et vaut `None` tant qu'une méthode de confiance
calibrée n'a pas été validée sur des données annotées. Ne pas inventer une
confiance numérique à partir d'un seuil arbitraire.

### Métriques M4

Les mesures sont calculées dans le polygone de la place :

| Clé | Signification |
|---|---|
| `polygon_area_px` | aire du polygone en pixels |
| `mask_pixels` | nombre de pixels du masque utile |
| `mean_intensity` | intensité moyenne de la frame dans la place |
| `std_intensity` | écart-type des intensités dans la place |
| `edge_pixels` | nombre de pixels de contour Canny |
| `edge_density` | proportion de pixels de contour |
| `diff_mean` | différence absolue moyenne avec la référence |
| `diff_median` | médiane de la différence |
| `diff_std` | écart-type de la différence |
| `diff_changed_pixels_raw` | pixels changés avant morphologie |
| `diff_changed_ratio_raw` | ratio changé avant morphologie |
| `diff_changed_pixels` | pixels changés après nettoyage |
| `diff_changed_ratio` | ratio changé après nettoyage |
| `canny_low`, `canny_high` | seuils Canny utilisés |
| `pixel_diff_threshold` | seuil de différence pixel utilisé |
| `decision` | votes, seuils et justifications de la décision |
| `status_source` | origine de la décision |
| `confidence_note` | rappel que la confiance n'est pas calibrée |

Cas particuliers :

- place indisponible : `metrics.reason = "space_unavailable"` ;
- place trop petite : `status = "uncertain"` et
  `metrics.reason = "mask_too_small"` ;
- erreur d'entrée tolérée par le mode lot :
  `status = "uncertain"` et `metrics.reason = "input_error"`.

## Historique SQLite (M6)

Table `detection_events` :

| Colonne | Type | Rôle |
|---|---|---|
| `id` | INTEGER | clé primaire |
| `space_id` | TEXT | identifiant de la place |
| `status` | TEXT | statut contrôlé par `CHECK` |
| `timestamp_utc` | TEXT | horodatage ISO 8601 UTC |
| `confidence` | REAL NULL | confiance facultative |
| `metrics_json` | TEXT | métriques JSON |
| `created_at_utc` | TEXT | date d'écriture UTC |

Les lectures utilisent un intervalle `[start, end)`. Les statistiques sont
pondérées par le temps. L'état initial est reconstitué à partir du dernier
événement antérieur au début de période.

## Évaluation

Une annotation de vérité terrain contient `space_id`, `status` et un `case_id`
facultatif. Les prédictions sont appariées par `(case_id, space_id)`. Voir
`docs/evaluation.md` pour le format des datasets et la définition des métriques.

## Modules amont et conventions

### M1 — frame acquise

`Frame.image` est une image OpenCV BGR `uint8` de forme `(hauteur, largeur, 3)`.
`index` est l'index logique de lecture, `timestamp_ms` provient du codec et peut
être absent. Aucun chemin de production n'est codé en dur.

### M3 — frame prétraitée

`ImagePreprocessor.process_pair(frame, reference)` retourne deux images
`uint8` 2D de mêmes dimensions. Le gris, CLAHE et le flou sont appliqués avec
exactement la même configuration à la frame et à la référence. Aucun
redimensionnement implicite.

### M7 — ombres

Les fonctions M7 travaillent sur des images BGR `uint8` 3 canaux. Le masque
retourné est `uint8` 0/255. `remove_shadows` retourne l'image corrigée, le masque
et `shadow_ratio`. M7 est optionnel et désactivé par défaut dans le dashboard.

### M8 — mouvement

`MotionResult` contient `foreground_mask`, `components`, `frame_index` et
`frame_area`. Chaque `MotionComponent` expose `bbox`, `area` et `centroid`.
`MotionCounter` retourne des `Crossing` avec une direction explicite
`forward` / `backward` ; aucune sémantique entrée/sortie n'est inventée.

### M10 — météo synthétique

`WeatherConfig(condition, intensity, seed)` produit des images `uint8` de même
forme et de même type. Toutes les variantes sont synthétiques et doivent être
étiquetées comme telles. M10 ne fournit aucune mesure météo réelle.

### Adaptateur M1/M2/M3

`VideoSnapshotProvider` construit un `ParkingSnapshot` à partir d'une source M1,
d'une configuration M2 et d'un prétraitement M3. Il vérifie que la frame et la
référence ont les mêmes dimensions et lève `PipelineError` sinon. M4 reste le
seul module qui décide de l'occupation.

## Convention image

M1 fournit des images BGR `uint8` 3 canaux. M3 et M4 travaillent sur des images
`uint8` 2D en niveaux de gris. La frame et la référence vide doivent avoir
exactement les mêmes dimensions. Si la résolution des polygones diffère de la
frame, `polygon_reference_size` doit être fourni explicitement au détecteur ;
aucune mise à l'échelle silencieuse n'est effectuée.
