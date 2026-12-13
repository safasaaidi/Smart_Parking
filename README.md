# Smart Parking

Projet de vision par ordinateur pour suivre l'occupation des places d'un parking
à partir d'une caméra fixe. Le dépôt contient un pipeline pédagogique en Python,
OpenCV, NumPy, Pandas, Streamlit et SQLite.

## Équipe et répartition

- **Aya** : M1 Acquisition, M2 Configuration des places, M3 Prétraitement,
  M7 Gestion des ombres, M8 Détection de mouvement, M10 Scénarios météo.
- **Safa** : M4 Détection d'occupation, M5 Dashboard, M6 Historique/statistiques,
  M9 Alertes/recommandations, évaluation transversale de M4.
- **Les deux** : intégration, tests et validation finale.

Les modules confiés à Aya ont été implémentés dans cette branche pour permettre
l'intégration de bout en bout. M10 reste un simulateur de conditions météo : il
ne s'agit pas d'une mesure météo réelle. L'évaluation de M4 est transversale et
distincte de M10 ; voir `docs/audit_safa.md` et `docs/aya_modules.md`.

## État actuel

Implémenté et testé :

- **M1** : lecture vidéo/caméra, index, horodatage, itération bornée ;
- **M2** : chargement, validation et sauvegarde atomique des places JSON ;
- **M3** : gris, CLAHE et flou gaussien configurables ;
- **M4** : détection explicable par indicateurs, sans confiance artificielle ;
- **M5** : dashboard Streamlit avec trois modes de source ;
- **M6** : persistance SQLite, déduplication, statistiques pondérées par le temps
  et séries temporelles ;
- **M7** : détection et suppression d'ombres dans l'espace HSV ;
- **M8** : MOG2, composantes connexes et comptage de franchissements ;
- **M9** : alertes, recommandations, transitions, incertitude et cooldown ;
- **M10** : scénarios météo synthétiques reproductibles (pluie, brouillard,
  nuit, neige) pour tests de robustesse ;
- **Évaluation** : matrice de confusion, precision/recall/F1, datasets annotés
  image/vidéo, rapport JSON ;
- **Intégration** : `VideoSnapshotProvider` relie M1 + M2 + M3 (+ M7) au dashboard ;
- tests unitaires, test d'intégration et démonstrations locales.

## Installation

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Le paquet n'a pas besoin d'être installé pour les commandes ci-dessous :
`app.py`, les scripts et `pytest` ajoutent `src/` au chemin de façon explicite.

## Lancement du dashboard

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Le dashboard propose trois modes :

1. **Démonstration locale** : images d'expérimentation du dépôt, import manuel
   d'images, référence vide et JSON de polygones. Les résultats sont affichés
   comme une démonstration, pas comme une validation réelle.
2. **Pipeline M1-M3 (vidéo)** : ouvre une vidéo ou un index de caméra, charge les
   places M2, applique M3 (et éventuellement M7), puis M4. La référence vide est
   une image ou une frame de la vidéo.
3. **Intégration M1-M3 (adaptateur)** : attend un objet conforme au protocole
   `SnapshotProvider` ; aucun flux caméra factice n'est créé.

La base SQLite par défaut est `data/outputs/parking_history.db`. Le chemin peut
être changé dans la barre latérale, par `SMART_PARKING_DB`, et la racine du
projet par `SMART_PARKING_ROOT`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Pour un fichier précis :

```powershell
.venv\Scripts\python.exe -m pytest tests\test_occupancy_detector.py -q
```

Les tests utilisent des images et vidéos synthétiques. Ils ne mesurent pas une
performance réelle.

## Démonstrations locales

Pipeline complet sur une frame de la vidéo d'expérimentation :

```powershell
.venv\Scripts\python.exe scripts\demo_pipeline.py --timestamp-ms 6000 `
    --annotated reports\demo_pipeline_6000.png `
    --output reports\demo_pipeline_6000.json
```

Avec suppression des ombres M7 :

```powershell
.venv\Scripts\python.exe scripts\demo_pipeline.py --timestamp-ms 9500 --shadow
```

Évaluation M4 sur les trois images locales (6 annotations de démonstration) :

```powershell
.venv\Scripts\python.exe scripts\demo_evaluation.py --output reports\demo_evaluation.json
```

Les deux scripts s'arrêtent avec un message explicite si les fichiers locaux
non versionnés sont absents. Leurs rapports portent la mention « démonstration ».

Voir `docs/evaluation.md` pour le format d'un vrai dataset annoté et
`docs/detection_calibration.md` pour la calibration des seuils.

## Architecture

```text
M1 Acquisition -> M3 Prétraitement -> M4 Occupation -> M5 / M6 / M9
M2 Configuration -> polygones utilisés par M1/M4/M5
M7 Ombres -> option avant M3
M8 Mouvement -> fonction complémentaire, ne remplace pas M4
M10 Météo -> variantes synthétiques pour tests de robustesse
Évaluation transversale -> annotations et métriques
```

Arborescence utile :

- `src/smart_parking/acquisition/` — M1 ;
- `src/smart_parking/configuration/` — M2 ;
- `src/smart_parking/preprocessing/` — M3 ;
- `src/smart_parking/detection/` — M4 ;
- `src/smart_parking/dashboard/` — M5 et sources ;
- `src/smart_parking/history/` — M6 ;
- `src/smart_parking/shadows/` — M7 ;
- `src/smart_parking/motion/` — M8 ;
- `src/smart_parking/alerts/` — M9 ;
- `src/smart_parking/weather/` — M10 synthétique ;
- `src/smart_parking/evaluation/` — évaluation de M4 ;
- `src/smart_parking/pipeline/` — adaptateur M1/M2/M3/M7 -> dashboard ;
- `config/parking_spaces.demo.json` — configuration de démonstration 1712×918 ;
- `scripts/demo_pipeline.py` — démonstration M1 -> M4 ;
- `scripts/demo_evaluation.py` — démonstration d'évaluation ;
- `docs/` — contrat, architecture, audit, modules d'Aya, calibration, évaluation.

## Intégration programmatique

Le fournisseur intégré lit une frame et sa référence :

```python
from smart_parking.dashboard import ParkingSnapshot, run_dashboard
from smart_parking.pipeline import VideoSnapshotProvider
from smart_parking.preprocessing import PreprocessConfig

provider = VideoSnapshotProvider(
    "data/raw/parking_mouvements.mp4",
    "config/parking_spaces.demo.json",
    reference_path="data/outputs/reference_vide.png",
    frame_timestamp_ms=6000,
    preprocess_config=PreprocessConfig(),
)

run_dashboard(live_provider=provider)
```

Un adaptateur personnalisé peut aussi retourner directement un `ParkingSnapshot` :

```python
class MonAdaptateur:
    def load_snapshot(self) -> ParkingSnapshot:
        # M1 : lire la frame ; M3 : grayscale/blur/CLAHE ;
        # M2 : fournir les Space(space_id, polygon, available).
        ...
```

Contraintes :

- `frame_gray` et `reference_gray` doivent être des tableaux `uint8` 2D de mêmes
  dimensions ;
- les polygones doivent être exprimés dans `polygon_reference_size` ;
- M4 reste le seul module qui décide de l'occupation ;
- aucun chemin absolu de production n'est codé en dur.

## Limites

- Aucun jeu de données réel annoté : les métriques de démonstration ne sont pas
  une performance de production.
- Les seuils M4 sont des points de départ à recalibrer par caméra.
- Seulement deux places et trois images d'expérimentation locales sont
  disponibles pour la démonstration.
- M10 génère des effets synthétiques ; il ne mesure ni ne corrige une météo
  réelle.
- M8 détecte le mouvement et ne remplace pas M4 pour les véhicules stationnaires.
- Aucune validation sur une caméra réelle n'a été effectuée.
- `confidence` reste `None` tant qu'une calibration n'est pas validée.
- Le dashboard analyse une frame à la fois, sans suivi vidéo continu.

## Données et Git

Les vidéos, images générées, bases SQLite et environnements virtuels ne doivent
pas être poussés. Les données locales restent dans `data/` et sont ignorées par
Git, sauf les fichiers `.gitkeep`.

Règles de collaboration :

1. Ne pas modifier le contrat de données partagé sans prévenir l'autre membre.
2. Travailler sur une branche par fonctionnalité.
3. Ne jamais pousser de vidéos lourdes, datasets, environnements virtuels ou
   fichiers `.env`.
4. Documenter les commandes et les changements importants.
