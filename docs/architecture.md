# Architecture et flux des données

```text
Caméra / vidéo
    |
    v
M1 Acquisition -----> frame OpenCV (BGR)
    |
    v
M7 Ombres (optionnel) -> pixels d'ombre corrigés ou masqués
    |
    v
M3 Prétraitement ---> image préparée (gris / CLAHE / flou)
    |
    v
M4 Occupation ------> résultat par place : free / occupied / uncertain / unavailable
    |                         |
    |                         +----> M5 Dashboard
    |                         +----> M6 Historique SQLite
    |                         +----> M9 Alertes / recommandations
    |
M2 Configuration ---> polygones des places + IDs (utilisés par M1/M4/M5)

M8 Mouvement <------- flux vidéo (MOG2, composantes, franchissements)
                      ne remplace pas M4 pour les véhicules stationnaires

M10 Météo -----------> variantes synthétiques (pluie, brouillard, nuit, neige)
                      pour tests de robustesse, pas une mesure réelle

Évaluation transversale de M4 ----> annotations, matrice de confusion, métriques
```

## Responsabilités

| Module | Rôle | Point d'entrée |
|---|---|---|
| M1 | Ouvrir une vidéo/caméra, lire des frames | `acquisition.VideoSource` |
| M2 | Charger/valider/sauvegarder les places JSON | `configuration.load_spaces_config` |
| M3 | Gris, CLAHE, flou gaussien | `preprocessing.ImagePreprocessor` |
| M4 | Décider l'occupation d'un polygone | `detection.detect_all_spaces` |
| M5 | Afficher, annoter, historiser | `dashboard.run_dashboard` |
| M6 | Persister et calculer des statistiques | `history.HistoryRepository` |
| M7 | Détecter/supprimer les ombres HSV | `shadows.remove_shadows` |
| M8 | Détecter le mouvement et compter des passages | `motion.MotionDetector` |
| M9 | Alertes et recommandations | `alerts.AlertEngine` |
| M10 | Générer des scénarios météo synthétiques | `weather.apply_weather` |

## Contrat d'occupation

Chaque place possède un identifiant stable. M4 retourne un état et des mesures
utiles au diagnostic. Les seuils sont à calibrer sur les images de la caméra ;
les valeurs d'exemple ne doivent pas être considérées comme des seuils réels.

## États normalisés

- `free` : place libre ;
- `occupied` : place occupée ;
- `uncertain` : décision non fiable ;
- `unavailable` : place fermée ou non utilisable.

## Point d'intégration important

M4 analyse l'occupation de chaque polygone. M8 analyse le mouvement des
véhicules. Un véhicule stationnaire peut ne plus apparaître comme mouvement dans
MOG2 : MOG2 ne remplace donc pas M4.

M7 corrige des ombres avant M3 lorsque la référence couleur est disponible. Une
mauvaise détection d'ombre peut effacer un véhicule sombre : l'option est donc
désactivée par défaut et doit être validée par caméra.

M10 ne s'exécute pas dans le flux temps réel. Il produit des variantes
synthétiques pour vérifier la robustesse du prétraitement et du détecteur.

## Clarification M10 / évaluation

La répartition de l'équipe attribue M10 aux scénarios météo (Aya). Le module
`smart_parking.weather` implémente des **simulations** clairement étiquetées.
L'évaluation de M4 (vérité terrain, matrice de confusion, precision/recall/F1)
est un travail transversal confié à Safa et implémenté dans
`src/smart_parking/evaluation/`. Les deux sujets ne doivent pas être confondus.

## Flux d'intégration du dashboard

```text
M1/M2/M3 (+ M7) --VideoSnapshotProvider--> ParkingSnapshot --> M5 Dashboard
                                                               |
                                                               v
                                                              M4
                                                               |
                         +---------------------+---------------+----------------+
                         v                     v                                v
                       M6 SQLite             M9 alertes                 annotation OpenCV
```

M5 ne décide jamais de l'occupation. Deux branchements sont disponibles :

- `VideoSnapshotProvider` : lecture réelle d'une vidéo/caméra, configuration M2
  et prétraitement M3, avec M7 optionnel ;
- protocole `SnapshotProvider` : adaptateur fourni par le code appelant.

Le mode démonstration du dashboard lit des fichiers locaux clairement signalés.

## Cycle de vie d'un snapshot

1. M2 charge et valide la configuration des places.
2. M1 ouvre la source et lit la frame demandée et la référence vide.
3. M7 corrige éventuellement les ombres de la frame par rapport à la référence.
4. M3 applique le même prétraitement à la frame et à la référence.
5. Le fournisseur construit un `ParkingSnapshot` et vérifie que les dimensions
   sont compatibles.
6. M4 analyse chaque place ; M5 affiche ; M6 persiste ; M9 évalue les alertes.

Aucun redimensionnement implicite n'est effectué. Si les polygones proviennent
d'une autre résolution, `polygon_reference_size` doit être fourni explicitement.
