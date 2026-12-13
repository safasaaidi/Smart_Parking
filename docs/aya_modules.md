# Modules M1, M2, M3, M7, M8 et M10

Ce document décrit les modules confiés à Aya, implémentés dans cette branche pour
permettre l'intégration. Il précise les API, les paramètres, les tests et les
limites. Aucune performance réelle n'est revendiquée.

## M1 — Acquisition

**Fichier** : `src/smart_parking/acquisition/video_source.py`

**Classes**

- `VideoSource(source, width=None, height=None, fps=None)` : encapsule
  `cv2.VideoCapture`. `source` accepte un chemin de fichier ou un index de
  caméra entier.
- `Frame` : `image` (BGR), `index`, `timestamp_ms`, `source`.
- `VideoSourceInfo` : largeur, hauteur, FPS et nombre de frames annoncés.

**Méthodes**

- `open()`, `release()`, `__enter__` / `__exit__` ;
- `read()` : frame suivante ou `None` en fin de flux ;
- `frames(max_frames=None, stride=1)` : itération bornée ;
- `seek_frame(index)` et `seek_ms(timestamp_ms)` ;
- `info()` et `background` n'existent pas ici : le fond appartient à M8.

**Erreurs** : `AcquisitionError` pour source vide, fichier absent, index négatif,
paramètre invalide ou lecture avant ouverture.

**Tests** : `tests/test_acquisition.py` écrit une petite vidéo MJPG synthétique
et vérifie lecture, métadonnées, `stride`, `max_frames`, `seek_frame`, contexte
et erreurs.

## M2 — Configuration des places

**Fichier** : `src/smart_parking/configuration/space_loader.py`

**API**

- `load_spaces_config(path)` ;
- `parse_spaces_config(payload)` ;
- `save_spaces_config(config, path)` avec remplacement atomique ;
- `ensure_unique_space_ids(spaces)` ;
- `ParkingSpacesConfig` : `spaces`, `image_size`, `camera_id`, `note`,
  `source_path`, `width`, `height`, `space_ids`.

**Validation**

- liste `spaces` non vide ;
- identifiants uniques et non vides ;
- polygones d'au moins 3 points entiers, d'aire strictement positive ;
- points dans l'image si `image_width` / `image_height` sont fournis ;
- `available` booléen ;
- `image_width` et `image_height` fournis ensemble.

**Erreurs** : `ConfigurationError`.

**Tests** : `tests/test_configuration.py` couvre l'aller-retour JSON, l'écriture
atomique et les configurations invalides.

## M3 — Prétraitement

**Fichier** : `src/smart_parking/preprocessing/image_preprocessor.py`

**API**

- `PreprocessConfig` : `use_clahe`, `clahe_clip_limit`,
  `clahe_tile_grid_size`, `use_blur`, `blur_kernel_size`, `blur_sigma` ;
- `to_grayscale(image)` : accepte 2D, BGR, BGRA, 1 canal ;
- `preprocess_image(image, config=None)` ;
- `ImagePreprocessor(config=None).process(image)` ;
- `process_pair(frame, reference)` : mêmes paramètres et contrôle des dimensions.

**Ordre** : gris -> CLAHE -> flou gaussien. `blur_kernel_size=1` désactive le
flou. Aucun redimensionnement implicite.

**Erreurs** : `PreprocessError` pour type non `uint8`, forme non supportée,
noyau pair, paramètre négatif ou dimensions différentes.

**Tests** : `tests/test_preprocessing.py` vérifie les conversions, la
déterminisme, la réduction du bruit, l'effet CLAHE et les erreurs.

## M7 — Ombres

**Fichier** : `src/smart_parking/shadows/shadow_removal.py`

**Principe** : une ombre assombrit sans fortement changer teinte et saturation.
Le masque combine :

- rapport `V_frame / V_fond` dans `[min_value_ratio, max_value_ratio]` ;
- différence de saturation <= `max_saturation_difference` ;
- différence circulaire de teinte <= `max_hue_difference` ;
- ouverture/fermeture morphologique et filtrage d'aire minimale.

**API**

- `ShadowConfig` ;
- `detect_shadows(frame_bgr, background_bgr, config=None) -> mask` ;
- `remove_shadows(..., fill="background" | "inpaint") -> ShadowRemovalResult`.

`ShadowRemovalResult` contient `image`, `mask`, `shadow_ratio` et
`shadow_pixels`.

**Limite** : un véhicule très sombre et peu saturé peut être confondu avec une
ombre. L'option est désactivée par défaut dans le dashboard.

**Tests** : `tests/test_shadows.py` couvre un patch sombre, un objet clair, un
objet coloré, le remplissage par le fond, l'inpainting et les seuils.

## M8 — Mouvement

**Fichier** : `src/smart_parking/motion/vehicle_motion.py`

**API**

- `MotionConfig` : historique MOG2, seuil de variance, ombres, learning rate,
  aires minimale/maximale, morphologie, warmup, connectivité ;
- `MotionDetector.detect(frame_gray) -> MotionResult` ;
- `MotionResult` : masque, composantes, aire, ratio, `is_motion`, `draw()` ;
- `MotionComponent` : boîte, aire, centroïde ;
- `MotionCounter` + `MotionCounterConfig` : suivi nearest-neighbor et comptage
  de franchissements d'une ligne orientée ;
- `Crossing` : piste, direction `forward` / `backward`, côtés et centroïde.

**Convention de comptage** : `forward` va du côté négatif vers le côté positif
de la ligne `line_start -> line_end`. Cette convention évite d'inventer une
sémantique « entrée/sortie » sans orientation de caméra documentée.

**Limite** : MOG2 ne détecte pas un véhicule stationnaire. M8 est complémentaire
de M4, pas un remplacement.

**Tests** : `tests/test_motion.py` vérifie un rectangle en mouvement, le reset,
les erreurs et les franchissements avant/arrière.

## M10 — Météo synthétique

**Fichier** : `src/smart_parking/weather/scenarios.py`

**API**

- `WeatherConfig(condition, intensity=0.5, seed=0)` ;
- `apply_weather(image, config)` ;
- `generate_weather_variants(image, intensity=0.5, seed=0)` ;
- `describe_weather(condition)`.

**Conditions** : `clear`, `rain`, `fog`, `night`, `snow`.

**Nature** : effets synthétiques reproductibles (assombrissement, voile, flou,
traînées, points blancs). Aucune mesure météo réelle, aucune correction
automatique et aucune performance de production ne sont revendiquées.

**Tests** : `tests/test_weather.py` vérifie forme/type, déterminisme, seeds
distincts, effets de luminosité et validation.

## Adaptateur d'intégration

**Fichier** : `src/smart_parking/pipeline/video_provider.py`

`VideoSnapshotProvider` combine :

1. `configuration.load_spaces_config` (M2) ;
2. `acquisition.VideoSource` (M1) ;
3. `shadows.remove_shadows` (M7, optionnel) ;
4. `preprocessing.ImagePreprocessor.process_pair` (M3) ;
5. `dashboard.sources.build_snapshot` pour produire un `ParkingSnapshot`.

**Paramètres principaux** : `source`, `config_path`, `reference_path` ou
`reference_frame_index`, `frame_index` ou `frame_timestamp_ms`,
`preprocess_config`, `shadow_config`.

**Erreurs** : `PipelineError` avec un message explicite (référence absente,
dimensions incompatibles, frame hors plage, source illisible).

**Tests** : `tests/test_pipeline.py` écrit une vidéo synthétique et vérifie le
snapshot, la détection M4 résultante, la référence image, les dimensions et les
erreurs.

## Commandes

```powershell
.venv\Scripts\python.exe -m pytest tests\test_acquisition.py tests\test_configuration.py tests\test_preprocessing.py tests\test_shadows.py tests\test_motion.py tests\test_weather.py tests\test_pipeline.py -q
```

```powershell
.venv\Scripts\python.exe scripts\demo_pipeline.py --timestamp-ms 6000
```

## Limites communes

- Aucune caméra réelle n'a été validée.
- Les seuils M3, M7 et M8 sont des valeurs de départ.
- M10 est synthétique et ne remplace pas des données météo réelles.
- La vidéo locale n'est pas versionnée ; la démonstration échoue clairement si
  elle est absente.
- Aucun module ne décide de l'occupation à la place de M4.
