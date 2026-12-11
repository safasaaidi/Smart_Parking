# Architecture et flux des données

```text
Caméra / vidéo
    |
    v
M1 Acquisition -----> frame OpenCV (BGR)
    |
    v
M2 Configuration ---> polygones des places + IDs
    |
    v
M3 Prétraitement ---> image préparée (grayscale / blur / CLAHE)
    |
    +------ M7 Ombres (option de prétraitement)
    |
    v
M4 Occupation ------> résultat par place : free / occupied / uncertain / unavailable
    |                         |
    |                         +----> M5 Dashboard
    |                         +----> M6 Historique SQLite
    |                         +----> M9 Alertes / recommandations
    |
M8 Mouvement <------- flux vidéo (fonction complémentaire : véhicules en mouvement,
    |                  comptage entrées/sorties ; différent de l'occupation stationnaire)
    |
    v
M10 Évaluation : scénarios météo, vérité terrain et métriques
```

## Contrat d'occupation
Chaque place doit avoir un identifiant stable. Le détecteur retourne un état et des mesures utiles au diagnostic. Les seuils sont à calibrer sur les images de votre caméra ; les valeurs d'exemple ne doivent pas être considérées comme des seuils réels.

## États normalisés
- `free` : place libre
- `occupied` : place occupée
- `uncertain` : décision non fiable
- `unavailable` : place fermée / non utilisable

## Point d'intégration important
M4 analyse l'occupation de chaque polygone. M8 analyse le mouvement des véhicules. Un véhicule stationnaire peut ne plus apparaître comme mouvement dans MOG2 : MOG2 ne remplace donc pas M4.
