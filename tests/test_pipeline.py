import numpy as np
import pandas as pd
import pytest

from energy_forecast.data_generation import generate_consumption
from energy_forecast.features import FEATURES, build_features
from energy_forecast.modeling import (baseline_metrics, candidate_models, compute_metrics,
                                      fit_and_score, needs_retraining, should_promote,
                                      temporal_split)
from energy_forecast.validation import validate


@pytest.fixture(scope="module")
def raw():
    return generate_consumption(days=120)


def test_generation(raw):
    assert len(raw) == 120 * 24 * 3
    assert (raw["consumption_kwh"] >= 0).all()


def test_drift_increases_consumption():
    normal = generate_consumption(days=60)
    drifted = generate_consumption(days=60, drift_factor=1.3, drift_days=10)
    assert drifted["consumption_kwh"].sum() > normal["consumption_kwh"].sum()


def test_validation_ok(raw):
    assert validate(raw) == []


def test_validation_detects_errors(raw):
    bad = raw.copy()
    bad.loc[0, "consumption_kwh"] = -5
    bad = pd.concat([bad, bad.head(1)])
    errors = validate(bad)
    assert any("gatives" in e for e in errors)
    assert any("doublons" in e for e in errors)


def test_features_no_nulls(raw):
    feat = build_features(raw)
    assert set(FEATURES).issubset(feat.columns)
    assert feat[FEATURES].isna().sum().sum() == 0
    assert (feat["hdd15"] >= 0).all()


def test_lag_24_has_no_leakage(raw):
    feat = build_features(raw)
    seg = raw[raw["segment"] == "residentiel"].set_index("timestamp")["consumption_kwh"]
    row = feat[feat["segment"] == "residentiel"].iloc[0]
    assert row["lag_24"] == seg[row["timestamp"] - pd.Timedelta(hours=24)]


def test_temporal_split(raw):
    train, test = temporal_split(build_features(raw), test_days=20)
    assert train["timestamp"].max() < test["timestamp"].min()


def test_metrics_sign_convention():
    m = compute_metrics([100, 100], [110, 110])
    assert m["bias"] == pytest.approx(10)   # ÃŽâ€ = PrÃƒÂ©dit - ObservÃƒÂ©
    assert m["mae"] == pytest.approx(10)


def test_model_beats_baseline(raw):
    train, test = temporal_split(build_features(raw), test_days=20)
    _, metrics = fit_and_score(candidate_models()["random_forest"], train, test)
    assert metrics["mae"] < baseline_metrics(test)["mae"]


def test_promotion_and_retraining_rules():
    assert should_promote(10, None)
    assert should_promote(9, 10)
    assert not should_promote(11, 10)
    assert needs_retraining(13, 10, 0, mean_consumption=1000)
    assert needs_retraining(10, 10, 80, mean_consumption=1000)
    assert not needs_retraining(10.5, 10, 10, mean_consumption=1000)

