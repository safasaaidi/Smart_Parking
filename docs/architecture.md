# Architecture et flux des données

```text
Caméra / vidéo
    |
    v
M1 Acquisition -----> frame OpenCV (BGR)
    |
    v
M3 Prétraitement ---> image préparée (grayscale / blur / CLAHE)
    |                         ^
    |                         |
    |                    M7 Ombres (option de prétraitement)
    v
M4 Occupation ------> résultat par place : free / occupied / uncertain / unavailable
    |                         |
    |                         +----> M5 Dashboard
    |                         +----> M6 Historique SQLite
    |                         +----> M9 Alertes / recommandations
    |
M2 Configuration ---> polygones des places + IDs (utilisés par M4/M5)

M8 Mouvement <------- flux vidéo (véhicules en mouvement, comptage entrées/sorties ;
                      ne remplace pas M4 pour les véhicules stationnaires)

Évaluation transversale de M4 ----> annotations, matrice de confusion, métriques
M10 Météo (Aya) -------------------> scénarios météo, module non fourni ici
```

## Contrat d'occupation

Chaque place doit avoir un identifiant stable. Le détecteur retourne un état et
des mesures utiles au diagnostic. Les seuils sont à calibrer sur les images de
la caméra ; les valeurs d'exemple ne doivent pas être considérées comme des
seuils réels.

## États normalisés

- `free` : place libre ;
- `occupied` : place occupée ;
- `uncertain` : décision non fiable ;
- `unavailable` : place fermée ou non utilisable.

## Point d'intégration important

M4 analyse l'occupation de chaque polygone. M8 analyse le mouvement des
véhicules. Un véhicule stationnaire peut ne plus apparaître comme mouvement dans
MOG2 : MOG2 ne remplace donc pas M4.

## Clarification M10 / évaluation

La répartition de l'équipe attribue M10 aux scénarios météo (Aya). Aucun module
météo n'est présent dans cette livraison. L'évaluation de M4 (vérité terrain,
matrice de confusion, precision/recall/F1) est un travail transversal confié à
Safa et implémenté dans `src/smart_parking/evaluation/`. Elle ne doit pas être
confondue avec les scénarios météo.

## Flux d'intégration du dashboard

```text
M1/M2/M3 (adaptateur) --ParkingSnapshot--> M5 Dashboard
                                             |
                                             v
                                            M4
                                             |
                       +---------------------+---------------------+
                       v                     v                     v
                     M6 SQLite             M9 alertes          annotation OpenCV
```

M5 ne décide jamais de l'occupation. Le pipeline M1/M2/M3 est branché via le
protocole `SnapshotProvider` de `smart_parking.dashboard.sources`. En attendant,
le mode démonstration lit des fichiers locaux clairement signalés.
