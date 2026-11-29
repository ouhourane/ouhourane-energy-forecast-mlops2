"""Étape 4 : entraînement, suivi MLflow et enregistrement dans Unity Catalog (alias Challenger)."""
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from energy_forecast.common import (MODEL_NAME, TABLE_FEATURES, base_parser,
                                    full_name, get_spark, read_table)
from energy_forecast.features import FEATURES
from energy_forecast.modeling import (baseline_metrics, candidate_models,
                                      fit_and_score, temporal_split)


def main():
    parser = base_parser("Entraînement")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--test-days", type=int, default=60)
    args = parser.parse_args()

    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(args.experiment)
    spark = get_spark()
    df = read_table(spark, full_name(args.catalog, args.schema, TABLE_FEATURES))
    train, test = temporal_split(df, args.test_days)
    print(f"Train : {len(train)} lignes | Test : {len(test)} lignes")

    base = baseline_metrics(test)
    print(f"Baseline lag_24 : {base}")

    best = None
    for name, model in candidate_models().items():
        with mlflow.start_run(run_name=name) as run:
            model, metrics = fit_and_score(model, train, test)
            mlflow.log_params({"model_type": name, "test_days": args.test_days,
                               "n_features": len(FEATURES), "train_rows": len(train)})
            mlflow.log_params({f"p_{k}": v for k, v in model.get_params().items()
                               if isinstance(v, (int, float, str)) and v is not None})
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            mlflow.log_metrics({f"baseline_{k}": v for k, v in base.items()})

            sample = train[FEATURES].head(5)
            # MLflow 3 : "name" remplace "artifact_path".
            # log_model retourne model_info, qui contient l'URI exacte du modèle (models:/m-...).
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(sample, model.predict(sample)),
                input_example=sample,
            )
            print(f"{name} : {metrics}")

            if best is None or metrics["mae"] < best["mae"]:
                best = {"name": name, "mae": metrics["mae"],
                        "run_id": run.info.run_id,
                        "model_uri": model_info.model_uri}

    if best["mae"] >= base["mae"]:
        raise RuntimeError("Aucun modèle ne bat la baseline : enregistrement annulé")

    uc_name = full_name(args.catalog, args.schema, MODEL_NAME)
    # On enregistre directement le modèle journalisé, sans dépendre des artefacts du run
    version = mlflow.register_model(best["model_uri"], uc_name)

    client = MlflowClient()
    client.set_registered_model_alias(uc_name, "Challenger", version.version)
    client.set_model_version_tag(uc_name, version.version, "model_type", best["name"])
    client.set_model_version_tag(uc_name, version.version, "source_run_id", best["run_id"])
    print(f"Meilleur modèle : {best['name']} -> {uc_name} v{version.version} @Challenger")


if __name__ == "__main__":
    main()