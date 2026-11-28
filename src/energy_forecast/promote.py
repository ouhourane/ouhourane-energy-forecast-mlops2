"""Étape 5 : validation Challenger vs Champion, puis promotion."""
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from energy_forecast.common import (MODEL_NAME, TABLE_FEATURES, base_parser,
                                    full_name, get_spark, read_table)
from energy_forecast.features import FEATURES, TARGET
from energy_forecast.modeling import compute_metrics, should_promote, temporal_split


def _score(uri, test):
    model = mlflow.pyfunc.load_model(uri)
    return compute_metrics(test[TARGET], model.predict(test[FEATURES]))


def main():
    parser = base_parser("Promotion du modèle")
    parser.add_argument("--min-gain", type=float, default=0.0)
    args = parser.parse_args()

    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient()
    uc_name = full_name(args.catalog, args.schema, MODEL_NAME)
    df = read_table(get_spark(), full_name(args.catalog, args.schema, TABLE_FEATURES))
    _, test = temporal_split(df)

    challenger = client.get_model_version_by_alias(uc_name, "Challenger")
    ch_metrics = _score(f"models:/{uc_name}@Challenger", test)
    print(f"Challenger v{challenger.version} : {ch_metrics}")

    try:
        champion = client.get_model_version_by_alias(uc_name, "Champion")
        cp_metrics = _score(f"models:/{uc_name}@Champion", test)
        print(f"Champion v{champion.version} : {cp_metrics}")
        champion_mae = cp_metrics["mae"]
    except MlflowException:
        print("Aucun Champion existant")
        champion_mae = None

    if should_promote(ch_metrics["mae"], champion_mae, args.min_gain):
        client.set_registered_model_alias(uc_name, "Champion", challenger.version)
        client.set_model_version_tag(uc_name, challenger.version, "reference_mae",
                                     str(ch_metrics["mae"]))
        print(f"Promotion : v{challenger.version} devient @Champion")
    else:
        print("Challenger rejeté : le Champion actuel est conservé")


if __name__ == "__main__":
    main()
