"""Étape 7 : surveillance de la performance et décision de réentraînement."""
from datetime import datetime, timezone

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from energy_forecast.common import (MODEL_NAME, TABLE_MONITORING, TABLE_PREDICTIONS,
                                    base_parser, full_name, get_spark, read_table,
                                    write_table)
from energy_forecast.modeling import compute_metrics, needs_retraining


def main():
    args = base_parser("Monitoring").parse_args()
    mlflow.set_registry_uri("databricks-uc")
    uc_name = full_name(args.catalog, args.schema, MODEL_NAME)
    champion = MlflowClient().get_model_version_by_alias(uc_name, "Champion")
    reference_mae = float(champion.tags.get("reference_mae", "nan"))

    spark = get_spark()
    pred = read_table(spark, full_name(args.catalog, args.schema, TABLE_PREDICTIONS))
    rows = []
    for segment, g in [("global", pred)] + list(pred.groupby("segment")):
        m = compute_metrics(g["observed_kwh"], g["predicted_kwh"])
        rows.append({"run_time": datetime.now(timezone.utc).replace(tzinfo=None),
                     "segment": segment, "model_version": str(champion.version),
                     "reference_mae": reference_mae, "mean_observed": float(g["observed_kwh"].mean()),
                     **m})
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    write_table(spark, report, full_name(args.catalog, args.schema, TABLE_MONITORING), mode="append")

    g = report[report["segment"] == "global"].iloc[0]
    retrain = needs_retraining(g["mae"], reference_mae, g["bias"],
                               mean_consumption=g["mean_observed"])
    print(f"Réentraînement nécessaire : {retrain}")
    try:  # transmet la décision à la tâche conditionnelle du Job
        from databricks.sdk.runtime import dbutils
        dbutils.jobs.taskValues.set(key="needs_retraining", value=str(retrain).lower())
    except Exception as exc:  # exécution hors Job
        print(f"taskValues non disponible : {exc}")


if __name__ == "__main__":
    main()
