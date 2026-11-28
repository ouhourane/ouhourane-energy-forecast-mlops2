"""Étape 2 : contrôles de qualité (Bronze -> Silver). Un échec arrête le Job."""
import pandas as pd

from energy_forecast.common import (TABLE_BRONZE, TABLE_SILVER, base_parser,
                                    full_name, get_spark, read_table, write_table)

REQUIRED_COLUMNS = ["timestamp", "segment", "temperature", "consumption_kwh"]


def validate(df: pd.DataFrame, max_null_rate: float = 0.01) -> list:
    """Retourne la liste des erreurs (vide = données valides)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Colonnes manquantes : {missing}"]
    if df.empty:
        return ["Aucune donnée"]

    errors = []
    null_rate = df[REQUIRED_COLUMNS].isna().mean().max()
    if null_rate > max_null_rate:
        errors.append(f"Taux de valeurs manquantes trop élevé : {null_rate:.2%}")
    if (df["consumption_kwh"] < 0).any():
        errors.append("Consommations négatives détectées")
    if (~df["temperature"].dropna().between(-45, 45)).any():
        errors.append("Températures hors de l'intervalle [-45, 45] °C")
    dup = df.duplicated(["timestamp", "segment"]).sum()
    if dup:
        errors.append(f"{dup} doublons (timestamp, segment)")
    return errors


def main():
    args = base_parser("Validation des données").parse_args()
    spark = get_spark()
    df = read_table(spark, full_name(args.catalog, args.schema, TABLE_BRONZE))

    errors = validate(df)
    if errors:
        raise ValueError("Validation échouée :\n- " + "\n- ".join(errors))
    print("Validation réussie")
    write_table(spark, df.dropna(), full_name(args.catalog, args.schema, TABLE_SILVER))


if __name__ == "__main__":
    main()
