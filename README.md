# Energy Forecast MLOps — projet de bout en bout sur Databricks

Prévision de la consommation électrique horaire (résidentiel, affaires, industriel)
avec un cycle MLOps complet : données → validation → features → entraînement →
MLflow → Unity Catalog → promotion → inférence → monitoring → réentraînement → CI/CD.

Environnement cible : **Databricks Free Edition** (catalogue `workspace`).

## Architecture

| Job | Tâches | Tables / ressources |
|---|---|---|
| `energy_data_pipeline` | generate_data → validate_data → build_features | bronze → silver → features |
| `energy_training` | train → promote | Expérience MLflow, modèle UC `@Challenger` / `@Champion` |
| `energy_inference_monitoring` | batch_inference → monitoring → check_retraining → retrain | predictions, model_monitoring |

Convention : **Δ = Prédit − Observé** (biais positif = surestimation).

## Étapes

1. Installation locale et tests : `uv sync` puis `uv run pytest -v`
2. Connexion Databricks : `databricks auth login --host <URL>` puis `databricks current-user me`
3. Validation du Bundle : `databricks bundle validate`
4. Déploiement dev : `databricks bundle deploy`
5. Pipeline de données : `databricks bundle run data_job`
6. Entraînement + promotion : `databricks bundle run training_job`
7. Inférence + monitoring : `databricks bundle run inference_job`
8. Simulation de dérive : `databricks bundle run data_job --params drift_factor=1.3,drift_days=20`
   puis `databricks bundle run inference_job` → le réentraînement se déclenche
9. Git + GitHub : branche, commit, Pull Request
10. CI/CD : secrets `DATABRICKS_HOST` et `DATABRICKS_TOKEN`, puis fusion dans `main` → déploiement `prod`
