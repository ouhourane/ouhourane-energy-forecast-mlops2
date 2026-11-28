"""Étape 6 : prédictions batch avec le modèle @Champion."""
from datetime import datetime, timezone

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from energy_forecast.common import (MODEL_NAME, TABLE_FEATURES, TABLE_PREDICTIONS,
                                    base_parser, full_name, get_spark, read_table,
                                    write_table)
from energy_forecast.features import FEATURES, TARGET


def main():
    parser = base_parser("Inférence batch")
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()

    mlflow.set_registry_uri("databricks-uc")
    uc_name = full_name(args.catalog, args.schema, MODEL_NAME)
    version = MlflowClient().get_model_version_by_alias(uc_name, "Champion").version
    model = mlflow.pyfunc.load_model(f"models:/{uc_name}@Champion")

    spark = get_spark()
    df = read_table(spark, full_name(args.catalog, args.schema, TABLE_FEATURES))
    recent = df[df["timestamp"] > df["timestamp"].max() - pd.Timedelta(days=args.days)].copy()

    out = recent[["timestamp", "segment", TARGET]].rename(columns={TARGET: "observed_kwh"})
    out["predicted_kwh"] = model.predict(recent[FEATURES])
    out["delta_kwh"] = out["predicted_kwh"] - out["observed_kwh"]   # Δ = Prédit - Observé
    out["model_version"] = str(version)
    out["prediction_time"] = datetime.now(timezone.utc).replace(tzinfo=None)
    write_table(spark, out, full_name(args.catalog, args.schema, TABLE_PREDICTIONS))


if __name__ == "__main__":
    main()
