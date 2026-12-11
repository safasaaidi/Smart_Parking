# Smart Parking — structure de départ

Projet de vision par ordinateur pour détecter l'occupation des places d'un parking à partir d'une caméra fixe.

## Équipe et répartition
- Aya : M1 Acquisition, M2 Configuration des places, M3 Prétraitement, M7 Gestion des ombres, M8 Détection de mouvement, M10 Scénarios météo.
- Safa : M4 Détection d'occupation, M5 Dashboard, M6 Historique/statistiques, M9 Alertes/recommandations.
- Les deux membres : intégration, tests et validation finale.

## Architecture
Le projet est organisé en package Python sous `src/smart_parking/`. Les modules communiquent via des contrats simples :
- une image OpenCV (`numpy.ndarray`) ;
- les places décrites par un identifiant et un polygone ;
- un résultat d'occupation par place (`free`, `occupied`, `uncertain`, `unavailable`) ;
- des événements horodatés enregistrés dans SQLite.

Cette archive est un **squelette organisé**, pas une application complète déjà fonctionnelle. Les fichiers `TODO` seront implémentés et raccordés progressivement avec les vraies fonctions de l'équipe.

## Installation (Windows / VS Code)
1. Extraire le ZIP.
2. Ouvrir le dossier `Smart_Parking_Starter` dans VS Code.
3. Créer un environnement virtuel :
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
4. Installer les dépendances :
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Copier `.env.example` vers `.env` si nécessaire. Ne jamais pousser `.env`.

## Lancement prévu
Quand les modules seront implémentés :
```powershell
streamlit run app.py
```
Le dashboard affichera les résultats de la chaîne vidéo. Pour l'instant, le lancement peut afficher un message indiquant que l'intégration est à compléter.

## Arborescence
- `src/smart_parking/acquisition/` — M1
- `src/smart_parking/configuration/` — M2
- `src/smart_parking/preprocessing/` — M3
- `src/smart_parking/detection/` — M4
- `src/smart_parking/dashboard/` — M5
- `src/smart_parking/history/` — M6
- `src/smart_parking/shadows/` — M7
- `src/smart_parking/motion/` — M8
- `src/smart_parking/alerts/` — M9
- `src/smart_parking/evaluation/` — M10
- `data/` — données locales (non suivies par Git, sauf `.gitkeep`)
- `tests/` — tests automatisés
- `docs/` — contrats et notes d'intégration

## GitHub
Avant le premier push :
```powershell
git init
git add .
git commit -m "Initial project structure"
git branch -M main
git remote add origin URL_DU_DEPOT
git push -u origin main
```
Si le dépôt existe déjà et contient des commits, ne fais pas `git push --force`. Il faudra d'abord récupérer son historique et vérifier avec l'équipe.

## Règles de collaboration
1. Ne pas modifier le contrat de données partagé sans prévenir l'autre membre.
2. Travailler sur une branche par fonctionnalité, par exemple `feature/m4-occupancy`.
3. Ne jamais pousser les vidéos lourdes, datasets, environnements virtuels ou fichiers `.env`.
4. Ajouter les commandes de lancement et les changements importants au README.
