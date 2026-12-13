# Évaluation de M4

## Principe

`smart_parking.evaluation` compare des prédictions d'occupation à une vérité
terrain. Les métriques ne sont calculées que si des annotations existent. Sans
vérité terrain, `accuracy`, `precision`, `recall`, `f1`, `macro_f1` et
`weighted_f1` valent `None`, avec une note explicative.

Une prédiction et une annotation sont appariées par la clé
`(case_id, space_id)`. `case_id` peut être `None`.

## Métriques

- **Matrice de confusion** : lignes = vérité terrain, colonnes = prédiction.
- **Support** : nombre d'échantillons annotés par classe.
- **Accuracy** : proportion de statuts correctement prédits parmi les
  annotations évaluées.
- **Precision** : `VP / (VP + FP)` pour une classe. `None` si aucune prédiction
  positive n'existe pour cette classe.
- **Recall** : `VP / (VP + FN)`. `None` si la classe n'a aucun support.
- **F1** : moyenne harmonique de precision et recall. Vaut `0` si la classe est
  présente dans la vérité terrain mais jamais prédite.
- **Macro F1** : moyenne des F1 des classes réellement présentes.
- **Weighted F1** : moyenne des F1 pondérée par le support.

Cas explicitement rapportés :

- prédiction manquante : comptée comme erreur, listée dans
  `missing_predictions` ;
- prédiction sans annotation : exclue des métriques, listée dans
  `unexpected_predictions` ;
- prédiction dupliquée : erreur de données ;
- statut inconnu : erreur de données ;
- échantillons ignorés via `ignore_statuses` : comptés dans `ignored_count`.

## Format JSON d'un dataset

```json
{
  "name": "dataset_annote",
  "description": "Décrire la caméra, la date et les conditions.",
  "polygon_reference_size": [1712, 918],
  "detector_config": {},
  "cases": [
    {
      "id": "frame_001",
      "image": "frames/frame_001.png",
      "reference": "frames/reference_vide.png",
      "spaces_file": "config/parking_spaces.demo.json",
      "ground_truth": {
        "P01": "free",
        "P02": "occupied"
      }
    }
  ]
}
```

Un cas peut aussi définir :

- `video` + `frame_index` ou `timestamp_ms` au lieu de `image` ;
- `spaces` directement au lieu de `spaces_file` ;
- `polygon_reference_size` et `detector_config` pour surcharger les valeurs
  globales.

Les chemins relatifs sont résolus par rapport au fichier JSON. Aucun chemin
absolu n'est imposé.

## Utilisation

```python
from smart_parking.evaluation import evaluate_dataset_file, format_report

report = evaluate_dataset_file("mon_dataset.json")
print(format_report(report))
```

Ou avec une configuration commune :

```python
from smart_parking.detection import DetectorConfig
from smart_parking.evaluation import evaluate_dataset_file

report = evaluate_dataset_file(
    "mon_dataset.json",
    config=DetectorConfig(diff_ratio_occupied=0.10),
)
```

## Données synthétiques et démonstration

Les tests utilisent des images synthétiques pour vérifier le code, pas pour
revendiquer une performance. Le script `scripts/demo_evaluation.py` utilise des
images d'expérimentation locales et six annotations de démonstration. Le rapport
porte la mention explicite `DÉMONSTRATION` et un avertissement.

Une accuracy de 1,000 sur ces six annotations ne signifie pas que le détecteur
fonctionne parfaitement sur un parking réel : l'échantillon est minuscule, les
conditions sont limitées et les images proviennent du même dispositif
d'expérimentation.
