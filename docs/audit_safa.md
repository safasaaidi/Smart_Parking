# Audit et décisions — livraison Safa (M4, M5, M6, M9, évaluation)

Date de l'audit : 2026-12-13. Branche de travail : `feature/safa`.

## 1. Périmètre audité

L'audit a précédé l'implémentation et a couvert :

- l'arborescence `src/smart_parking/`, `tests/`, `config/`, `docs/`, `data/` et `experiments/` ;
- les modèles partagés `Space` et `OccupancyResult` ;
- les contrats `docs/data_contract.md` et `docs/architecture.md` ;
- les scripts d'expérimentation existants (`testt_image.py`, dossier `experiments/`) ;
- les images et la vidéo locales ;
- les dépendances et la configuration `pytest`.

Les modules d'Aya (`acquisition`, `configuration`, `preprocessing`, `shadows`,
`motion`) n'ont pas été réimplémentés ni remplacés. Ils étaient encore des
squelettes au moment de l'audit. Le dashboard lit donc une configuration JSON et
des images locales via un adaptateur explicite, en attendant le branchement du
pipeline M1/M2/M3.

## 2. Constats importants

### 2.1 Erreur de syntaxe dans le socle

Un caractère `e` parasite terminait `src/smart_parking/common/models.py`. Le
module partagé ne pouvait pas être importé, donc tous les modules dépendaient
d'un socle cassé. Le caractère a été retiré, sans modifier les champs du contrat
`space_id`, `polygon`, `available`, `status`, `timestamp`, `confidence`,
`metrics`.

### 2.2 Conflit de documentation sur M10

Le `README.md` et `docs/architecture.md` attribuaient l'évaluation à M10, alors
que la répartition fournie par l'équipe attribue M10 aux scénarios météo (Aya)
et confie l'évaluation à Safa de façon transversale.

Décision : aucun module météo n'a été créé pendant l'audit initial. L'évaluation
de M4 est implémentée dans `smart_parking.evaluation`. La documentation
d'architecture distingue clairement les deux sujets. Les modules d'Aya, y
compris un simulateur météo M10, ont ensuite été implémentés pour permettre
l'intégration de bout en bout (voir `docs/aya_modules.md`).

### 2.3 Configuration d'exemple non représentative

`config/parking_spaces.example.json` est une configuration fictive en
1280×720. Elle ne doit pas servir de calibration réelle. Les mesures et la
démonstration utilisent les deux polygones réellement mesurés dans les
expérimentations locales, à la résolution 1712×918 :

- place rouge : `[(514,587), (687,585), (652,815), (460,819)]` ;
- place bleue : `[(687,585), (825,585), (825,803), (652,815)]`.

Ces polygones restent des polygones d'expérimentation, pas une calibration de
production. Ils sont dans `config/parking_spaces.demo.json`, explicitement
marqué comme démonstration.

### 2.4 Référence vide suspecte

`data/outputs/places_vides_fin.png` est très sombre (moyenne proche de 0,5) et
ne peut pas servir de référence vide fiable ni de vérité terrain. Le fichier
n'a pas été supprimé. La démonstration utilise `data/outputs/reference_vide.png`,
qui est une image réelle compatible avec les frames en 1712×918.

### 2.5 Assets existants conservés

Les images, la vidéo, `gray_pixels.csv`, les scripts d'expérimentation et
`testt_image.py` n'ont pas été supprimés ni remplacés. Les nouveaux fichiers de
démonstration sont séparés et identifiés.

## 3. Mesures de référence sur les images locales

Ces valeurs ont été observées avec la configuration M4 par défaut, uniquement
pour vérifier que le détecteur réagit de façon cohérente sur les images du
dépôt.

| Image | Place | Statut observé | Ratio changé | Diff. moyenne | Écart-type | Densité contours |
|---|---|---:|---:|---:|---:|---:|
| `seule_rouge_occupee.png` | P01 rouge | `occupied` | 0,230 | 20,61 | 40,63 | 0,212 |
| `seule_rouge_occupee.png` | P02 bleue | `free` | 0,000 | 1,54 | 20,24 | 0,199 |
| `places_occupees.png` | P01 rouge | `occupied` | 0,230 | 20,61 | 40,63 | 0,212 |
| `places_occupees.png` | P02 bleue | `occupied` | 0,293 | 23,44 | 41,12 | 0,204 |
| `reference_vide.png` | P01 rouge | `free` | 0,000 | 0,00 | 23,79 | 0,203 |
| `reference_vide.png` | P02 bleue | `free` | 0,000 | 0,00 | 20,32 | 0,205 |

Interprétation limitée : ces images ne constituent pas un jeu de test
représentatif. Elles valident le câblage et le comportement attendu sur les
données disponibles, pas la performance sur un parking réel.

## 4. Décisions d'implémentation

### M4 — détection d'occupation

- Décision explicable par votes d'indicateurs : ratio de pixels changés,
  différence moyenne, écart-type, et densité de contours Canny en option.
- Deux votes concordants minimum pour `free` ou `occupied`; votes
  contradictoires ou insuffisants donnent `uncertain`.
- `confidence` reste `None` : aucune probabilité calibrée n'est disponible.
- La référence vide est obligatoire. Son absence lève une erreur explicite au
  lieu de décider sans référence.
- Une place `available=False` retourne `unavailable` sans lire les pixels.
- Les polygones sont mis à l'échelle uniquement lorsque
  `polygon_reference_size` diffère de la frame, avec une transformation
  explicite.
- Le traitement par lot est fail-fast par défaut. `continue_on_error=True`
  transforme une erreur locale en résultat `uncertain` explicite.

### M6 — historique SQLite

- SQLite choisi pour la persistance locale fiable, les transactions ACID,
  l'absence de serveur et la compatibilité avec les redémarrages Streamlit.
- Timestamps normalisés en UTC. Les timestamps naïfs sont interprétés comme UTC.
- Déduplication des changements de statut identiques consécutifs, avec fenêtre
  optionnelle pour des snapshots périodiques.
- Statistiques pondérées par le temps, pas par le nombre d'événements.
- Le temps incertain et indisponible est rapporté séparément et exclu du taux
  d'occupation résolu.

### M9 — alertes et recommandations

- Une place `uncertain` ne produit jamais d'alerte définitive de parking
  complet. Le cas produit `parking_full_unconfirmed`.
- Les alertes répétitives sont limitées par un cooldown et par l'état de
  transition entre deux évaluations.
- Les recommandations ne citent que des places réellement `free`.
- Les tendances utilisent la série temporelle M6 et restent des indicateurs,
  pas des probabilités.

### M5 — dashboard

- Les fonctions pures (synthèse, annotation OpenCV, DataFrames) sont séparées de
  Streamlit et testées.
- Le mode « démonstration locale » est explicitement signalé dans l'interface.
- Le mode « intégration M1-M3 » attend un `SnapshotProvider`; aucun faux flux
  caméra n'est simulé.
- Le détecteur M4 reste le seul module qui décide de l'occupation.

### Évaluation

- Les métriques sont calculées uniquement à partir d'annotations fournies.
- Sans vérité terrain, les métriques valent `None` et un rapport explicatif est
  produit.
- Une prédiction manquante est comptée comme erreur et signalée.
- Une prédiction sans annotation est exclue des métriques et signalée.
- Le script de démonstration utilise 3 images et 6 annotations locales,
  clairement étiquetées comme démonstration.

## 5. Validation réalisée

- Tests unitaires M4 sur images synthétiques et cas d'erreur.
- Tests M6 sur persistance, déduplication, UTC, filtres, statistiques et séries.
- Tests M9 sur complet, presque complet, recommandations, transitions,
  incertitude et cooldown.
- Tests M5 sur synthèse, annotation, polygones mis à l'échelle, DataFrames et
  chargement de configuration.
- Tests d'évaluation sur prédictions parfaites, erreurs, classes absentes,
  prédictions manquantes et dataset synthétique exécutant réellement M4.
- Test d'intégration M4 → M6 → M9 → M5 → évaluation sur une scène synthétique.
- Tests M1, M2, M3, M7, M8, M10 et de l'adaptateur M1/M2/M3 → dashboard.
- Exécution manuelle de l'évaluation sur les 3 images locales : 6/6 annotations
  de démonstration correctement classées. Ce résultat n'est pas une performance
  de production.
- Exécution manuelle du pipeline M1 → M2 → M3 → M4 sur la vidéo locale
  (frame 6000 ms : P01 occupée, P02 libre ; frame 9500 ms avec M7 : deux places
  occupées). Ce sont des vérifications de câblage, pas des performances.

Commande de test :

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## 6. Limites restantes

- Pas de jeu de données réel annoté, donc pas de précision/rappel/F1
  représentatifs d'un parking réel.
- Les seuils par défaut sont des points de départ sur les images du dépôt, pas
  une calibration universelle.
- Seulement deux places expérimentales et trois images de démonstration.
- M1, M2, M3, M7, M8 et M10 sont désormais implémentés et testés, mais aucune
  caméra réelle n'a été validée.
- M10 génère des scénarios météo synthétiques, pas une mesure météo réelle.
- La confiance reste non calibrée et vaut `None`.
- Le dashboard ne réalise pas de suivi vidéo continu ; il analyse une frame à la
  fois.
