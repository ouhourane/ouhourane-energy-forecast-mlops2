"""Fonctions ML pures (sans Spark ni MLflow) : faciles à tester avec pytest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from energy_forecast.features import FEATURES, TARGET


def temporal_split(df: pd.DataFrame, test_days: int = 60):
    """Séparation temporelle : les derniers jours servent de test (jamais aléatoire)."""
    cutoff = pd.to_datetime(df["timestamp"]).max() - pd.Timedelta(days=test_days)
    ts = pd.to_datetime(df["timestamp"])
    return df[ts <= cutoff].copy(), df[ts > cutoff].copy()


def compute_metrics(y_true, y_pred) -> dict:
    """Δ = Prédit - Observé : biais positif = surestimation."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    delta = y_pred - y_true
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(delta))),
            "rmse": float(np.sqrt(np.mean(delta ** 2))),
            "bias": float(np.mean(delta)),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0.0}


def candidate_models(seed: int = 42) -> dict:
    return {"linear_regression": LinearRegression(),
            "random_forest": RandomForestRegressor(n_estimators=100, max_depth=12,
                                                   min_samples_leaf=5, n_jobs=-1,
                                                   random_state=seed)}


def baseline_metrics(test: pd.DataFrame) -> dict:
    """Référence naïve : même heure la veille (lag_24)."""
    return compute_metrics(test[TARGET], test["lag_24"])


def fit_and_score(model, train: pd.DataFrame, test: pd.DataFrame):
    model.fit(train[FEATURES], train[TARGET])
    pred = model.predict(test[FEATURES])
    return model, compute_metrics(test[TARGET], pred)


def should_promote(challenger_mae: float, champion_mae, min_gain: float = 0.0) -> bool:
    """Promouvoir si aucun champion, ou si le challenger est meilleur d'au moins min_gain (%)."""
    if champion_mae is None:
        return True
    return challenger_mae < champion_mae * (1 - min_gain)


def needs_retraining(current_mae: float, reference_mae: float, current_bias: float,
                     mae_ratio: float = 1.20, bias_limit_pct: float = 0.05,
                     mean_consumption: float = 1.0) -> bool:
    """Réentraîner si la MAE se dégrade de >20 % ou si le biais dépasse 5 % de la consommation."""
    return (current_mae > mae_ratio * reference_mae
            or abs(current_bias) > bias_limit_pct * mean_consumption)