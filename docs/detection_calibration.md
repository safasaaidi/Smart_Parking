# Calibration et limites de M4

## Principe

M4 compare une frame prétraitée en niveaux de gris à une référence vide, à
l'intérieur du polygone de chaque place. Aucun réseau de neurones et aucun score
de confiance inventé ne sont utilisés.

Quatre indicateurs peuvent voter :

1. `diff_changed_ratio` : proportion de pixels du polygone dont la différence
   avec la référence dépasse `pixel_diff_threshold` ;
2. `diff_mean` : différence absolue moyenne avec la référence ;
3. `std_intensity` : écart-type des intensités dans la place courante ;
4. `edge_density` : proportion de pixels de contour Canny dans la place
   (optionnel).

Pour chaque indicateur, deux seuils définissent trois zones :

```text
valeur <= seuil_libre          -> vote free
seuil_libre < valeur < seuil_occupé -> abstention
valeur >= seuil_occupé         -> vote occupied
```

La décision finale exige `min_free_votes` votes libres ou
`min_occupied_votes` votes occupés. Si les deux camps atteignent leur minimum,
ou si aucun ne l'atteint, le résultat est `uncertain`.

## Valeurs par défaut

Fichier : `src/smart_parking/detection/config.py`.

| Paramètre | Valeur |
|---|---:|
| `pixel_diff_threshold` | 20 |
| `diff_ratio_free` | 0,02 |
| `diff_ratio_occupied` | 0,08 |
| `diff_mean_free` | 5,0 |
| `diff_mean_occupied` | 12,0 |
| `std_free` | 30,0 |
| `std_occupied` | 35,0 |
| `edge_density_free` | 0,05 |
| `edge_density_occupied` | 0,45 |
| `min_free_votes` | 2 |
| `min_occupied_votes` | 2 |
| `enable_edge_vote` | vrai |
| `morph_kernel_size` | 5 |
| `min_mask_pixels` | 50 |

Ces valeurs sont des points de départ observés sur les images
d'expérimentation 1712×918 du dépôt. Elles ne sont **pas** une calibration
universelle.

## Procédure de calibration recommandée

1. Choisir une caméra et une résolution fixes.
2. Capturer une référence réellement vide, à la même résolution et dans des
   conditions d'éclairage comparables.
3. Annoter quelques frames avec les statuts réels de chaque place.
4. Lancer l'évaluation et examiner la matrice de confusion, pas seulement
   l'accuracy.
5. Ajuster d'abord `pixel_diff_threshold`, puis les couples de seuils. Conserver
   une zone d'incertitude entre les seuils libre et occupé.
6. Rejouer l'évaluation sur des images non utilisées pour le réglage.
7. Documenter la caméra, la résolution, la date, les conditions et le nombre
   d'échantillons.

## Évaluation de démonstration

```powershell
.venv\Scripts\python.exe scripts\demo_evaluation.py --output reports\demo_evaluation.json
```

Le script utilise :

- `data/outputs/reference_vide.png` ;
- `data/outputs/seule_rouge_occupee.png` ;
- `data/outputs/places_occupees.png` ;
- `config/parking_spaces.demo.json`.

Il produit 6 comparaisons (2 places × 3 images). Le rapport est explicitement
étiqueté comme démonstration. Il ne doit pas être présenté comme une performance
sur un parking réel.

## Limites

- Une référence vide unique ne gère pas les changements globaux d'éclairage, la
  pluie, la neige ou les ombres fortes sans prétraitement adapté.
- Un véhicule sombre sur un asphalte sombre peut produire peu de différence.
- Une place partiellement masquée peut être `uncertain`.
- Le détecteur ne suit pas un véhicule dans le temps ; il analyse une frame.
- La vidéo doit être lue frame par frame par M1, et la référence doit rester
  compatible en dimensions.
