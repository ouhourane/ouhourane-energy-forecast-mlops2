"""Ã‰tape 3 : feature engineering (Silver -> Gold).

PrÃ©vision Ã  J+1 : on n'utilise que l'information connue au moins 24 h avant
(lag_24, lag_168, moyenne mobile dÃ©calÃ©e de 24 h) pour Ã©viter toute fuite.
"""
import pandas as pd

from energy_forecast.common import (TABLE_FEATURES, TABLE_SILVER, base_parser,
                                    full_name, get_spark, read_table, write_table)

SEGMENT_CODES = {"residentiel": 0, "affaires": 1, "industriel": 2}
TARGET = "consumption_kwh"
FEATURES = ["segment_code", "temperature", "hdd15", "hour", "day_of_week", "month",
            "is_weekend", "lag_24", "lag_168", "rolling_mean_24"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["segment", "timestamp"]).reset_index(drop=True).copy()
    ts = pd.to_datetime(df["timestamp"])

    df["segment_code"] = df["segment"].map(SEGMENT_CODES)
    df["hdd15"] = (15 - df["temperature"]).clip(lower=0)
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_of_week
    df["month"] = ts.dt.month
    df["is_weekend"] = (ts.dt.day_of_week >= 5).astype(int)

    grp = df.groupby("segment")[TARGET]
    df["lag_24"] = grp.shift(24)
    df["lag_168"] = grp.shift(168)
    df["rolling_mean_24"] = grp.transform(lambda s: s.shift(24).rolling(24).mean())

    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    df[FEATURES] = df[FEATURES].astype("float64")  # types stables pour la signature MLflow
    return df[["timestamp", "segment"] + FEATURES + [TARGET]]


def main():
    args = base_parser("Construction des features").parse_args()
    spark = get_spark()
    df = read_table(spark, full_name(args.catalog, args.schema, TABLE_SILVER))
    write_table(spark, build_features(df), full_name(args.catalog, args.schema, TABLE_FEATURES))


if __name__ == "__main__":
    main()
