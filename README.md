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

M10 et l'évaluation sont deux sujets distincts : M10 concerne la météo (Aya) et
n'est pas implémenté ici ; l'évaluation de M4 est transversale (Safa). Voir
`docs/audit_safa.md`.

## État actuel

Implémenté et testé :

- **M4** : détection explicable par indicateurs, sans confiance artificielle ;
- **M5** : dashboard Streamlit avec mode démonstration et contrat d'intégration
  M1/M2/M3 ;
- **M6** : persistance SQLite, déduplication, statistiques pondérées par le temps
  et séries temporelles ;
- **M9** : alertes, recommandations, transitions, incertitude et cooldown ;
- **Évaluation** : matrice de confusion, precision/recall/F1, datasets annotés
  image/vidéo, rapport JSON ;
- tests unitaires et test d'intégration.

Modules d'Aya encore à brancher : `acquisition`, `configuration`,
`preprocessing`, `shadows`, `motion`. Le dashboard ne simule pas leur flux ; il
attend un `SnapshotProvider` ou utilise une démonstration locale explicitement
signalée.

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

Le dashboard propose deux modes :

1. **Démonstration locale** : images d'expérimentation du dépôt, import manuel
   d'images, référence vide et JSON de polygones. Les résultats sont affichés
   comme une démonstration, pas comme une validation réelle.
2. **Intégration M1-M3** : attendu un objet conforme au protocole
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

## Évaluation M4

Les tests utilisent des images synthétiques clairement identifiées. Ils ne
mesurent pas la performance réelle du détecteur.

Démonstration sur les trois images locales du dépôt (6 annotations) :

```powershell
.venv\Scripts\python.exe scripts\demo_evaluation.py --output reports\demo_evaluation.json
```

Le rapport indique explicitement qu'il s'agit d'une démonstration. Voir
`docs/evaluation.md` pour le format d'un vrai dataset annoté et
`docs/detection_calibration.md` pour la calibration des seuils.

## Architecture

```text
M1 Acquisition -> M3 Prétraitement -> M4 Occupation -> M5 / M6 / M9
M2 Configuration -> polygones utilisés par M4 et M5
M7 Ombres -> option de prétraitement
M8 Mouvement -> fonction complémentaire, ne remplace pas M4
Évaluation transversale -> annotations et métriques
M10 Météo (Aya) -> non fourni dans cette livraison
```

Arborescence utile :

- `src/smart_parking/detection/` — M4 ;
- `src/smart_parking/dashboard/` — M5 et adaptateur de sources ;
- `src/smart_parking/history/` — M6 ;
- `src/smart_parking/alerts/` — M9 ;
- `src/smart_parking/evaluation/` — évaluation de M4 ;
- `config/parking_spaces.demo.json` — configuration de démonstration 1712×918 ;
- `scripts/demo_evaluation.py` — démonstration d'évaluation ;
- `docs/` — contrat, architecture, audit, calibration, évaluation.

## Contrat d'intégration avec M1/M2/M3

Un adaptateur doit fournir un `ParkingSnapshot` :

```python
from smart_parking.dashboard import ParkingSnapshot, run_dashboard

class MonAdaptateur:
    def load_snapshot(self) -> ParkingSnapshot:
        # M1 : lire la frame ; M3 : grayscale/blur/CLAHE ;
        # M2 : fournir les Space(space_id, polygon, available).
        ...

run_dashboard(live_provider=MonAdaptateur())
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
- M1/M2/M3 ne sont pas encore branchés.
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
