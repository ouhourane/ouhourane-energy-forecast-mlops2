"""Ã‰tape 1 : gÃ©nÃ©ration de donnÃ©es synthÃ©tiques (Bronze)."""
import numpy as np
import pandas as pd

from energy_forecast.common import (TABLE_BRONZE, base_parser, ensure_schema,
                                    full_name, get_spark, write_table)

SEGMENTS = {"residentiel": 1000.0, "affaires": 1600.0, "industriel": 2500.0}


def _hour_profile(segment: str, hour: np.ndarray, weekend: np.ndarray) -> np.ndarray:
    if segment == "residentiel":   # pointes matin et soir
        return 0.25 * np.exp(-((hour - 7) ** 2) / 4) + 0.35 * np.exp(-((hour - 18) ** 2) / 6)
    if segment == "affaires":      # heures de bureau en semaine
        return np.where((hour >= 8) & (hour <= 18) & (~weekend), 0.40, 0.0)
    return np.full(hour.shape, 0.10)  # industriel : profil plat


def generate_consumption(start: str = "2024-01-01", days: int = 730, seed: int = 42,
                         drift_factor: float = 1.0, drift_days: int = 0) -> pd.DataFrame:
    """Consommation horaire par segment, influencÃ©e par tempÃ©rature, heure et week-end.

    drift_factor / drift_days : multiplie la consommation des derniers jours
    pour simuler un changement de comportement (test du monitoring).
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq=pd.Timedelta(hours=1))
    doy = np.asarray(ts.day_of_year)
    hour = np.asarray(ts.hour)
    weekend = np.asarray(ts.day_of_week >= 5)

    # Climat de type MontrÃ©al : ~ -10 Â°C mi-janvier, ~ +22 Â°C mi-juillet
    temperature = (6 - 16 * np.cos(2 * np.pi * (doy - 15) / 365)
                   + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
                   + rng.normal(0, 3, len(ts)))
    hdd15 = np.clip(15 - temperature, 0, None)

    frames = []
    for segment, base in SEGMENTS.items():
        conso = base * (1 + 0.035 * hdd15 + _hour_profile(segment, hour, weekend)
                        - 0.10 * weekend) + rng.normal(0, 0.03 * base, len(ts))
        frames.append(pd.DataFrame({"timestamp": ts, "segment": segment,
                                    "temperature": temperature.round(2),
                                    "consumption_kwh": np.clip(conso, 0, None).round(2)}))
    df = pd.concat(frames, ignore_index=True)

    if drift_days > 0 and drift_factor != 1.0:
        limit = df["timestamp"].max() - pd.Timedelta(days=drift_days)
        mask = df["timestamp"] > limit
        df.loc[mask, "consumption_kwh"] = (df.loc[mask, "consumption_kwh"] * drift_factor).round(2)
    return df


def main():
    parser = base_parser("GÃ©nÃ©ration des donnÃ©es Bronze")
    parser.add_argument("--drift-factor", type=float, default=1.0)
    parser.add_argument("--drift-days", type=int, default=0)
    args = parser.parse_args()

    spark = get_spark()
    ensure_schema(spark, args.catalog, args.schema)
    df = generate_consumption(drift_factor=args.drift_factor, drift_days=args.drift_days)
    write_table(spark, df, full_name(args.catalog, args.schema, TABLE_BRONZE))


if __name__ == "__main__":
    main()
