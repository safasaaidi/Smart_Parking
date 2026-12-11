# Workflow Git conseillé

- `main` : version intégrée et testée.
- `feature/m1-acquisition`, `feature/m2-space-config`, `feature/m3-preprocessing`
- `feature/m4-occupancy`, `feature/m5-dashboard`, `feature/m6-history`, `feature/m9-alerts`
- `feature/m7-shadows`, `feature/m8-motion`, `feature/m10-evaluation`

Avant de fusionner : exécuter les tests, vérifier le README et demander une revue à l'autre membre.
Ne jamais pousser les datasets, vidéos, `.venv`, bases SQLite ou `.env`.
