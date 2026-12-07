"""Unit tests for src/model.py, using a small synthetic incident table."""
import numpy as np
import pandas as pd
import pytest

from src.clean import CAT_COLS
from src.model import FEATURES, TARGET, build_pipeline, evaluate, fit_and_evaluate

METRIC_KEYS = {"accuracy", "precision", "recall", "f1", "roc_auc"}


def make_incidents(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Synthetic cleaned incidents where lower-priority tickets meet the SLA more often."""
    rng = np.random.default_rng(seed)
    priority = rng.integers(1, 5, n)
    df = pd.DataFrame({
        "opened_at": pd.date_range("2016-02-01", periods=n, freq="h"),
        "impact": rng.integers(1, 4, n),
        "urgency": rng.integers(1, 4, n),
        "priority": priority,
        "hour": rng.integers(0, 24, n),
        "weekday": rng.integers(0, 7, n),
        "unassigned": rng.random(n) < 0.3,
        "no_group": rng.random(n) < 0.1,
        "out_of_hours": rng.random(n) < 0.4,
    })
    for c in CAT_COLS:
        df[c] = rng.choice([f"{c}_{i}" for i in range(5)], n)
    p_ok = np.clip(0.9 - 0.25 * (4 - priority), 0.05, 0.95)   # strong, learnable signal
    df[TARGET] = rng.random(n) < p_ok
    return df


@pytest.fixture(scope="module")
def incidents() -> pd.DataFrame:
    return make_incidents()


@pytest.mark.parametrize("kind", ["baseline", "improved"])
def test_pipeline_fits_and_predicts(incidents, kind):
    pipe = build_pipeline(kind)
    pipe.fit(incidents[FEATURES], incidents[TARGET])
    pred = pipe.predict(incidents[FEATURES])
    assert len(pred) == len(incidents)
    assert set(np.unique(pred)) <= {False, True}


@pytest.mark.parametrize("kind", ["baseline", "improved"])
def test_probabilities_are_valid(incidents, kind):
    pipe = build_pipeline(kind)
    pipe.fit(incidents[FEATURES], incidents[TARGET])
    proba = pipe.predict_proba(incidents[FEATURES])
    assert proba.shape == (len(incidents), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        build_pipeline("magic")


def test_unseen_category_does_not_crash(incidents):
    """A caller or location never seen in training must still get a prediction."""
    pipe = build_pipeline("baseline")
    pipe.fit(incidents[FEATURES], incidents[TARGET])
    new = incidents[FEATURES].head(5).copy()
    new["caller_id"] = "Caller never seen before"
    assert len(pipe.predict(new)) == 5


def test_evaluate_returns_all_metrics_in_range(incidents):
    pipe = build_pipeline("baseline")
    pipe.fit(incidents[FEATURES], incidents[TARGET])
    m = evaluate(pipe, incidents[FEATURES], incidents[TARGET])
    assert set(m) == METRIC_KEYS
    assert all(0.0 <= v <= 1.0 for v in m.values())


def test_fit_and_evaluate_uses_time_split(incidents):
    pipe, metrics, info = fit_and_evaluate(incidents, "baseline")
    assert info["n_train"] + info["n_test"] == len(incidents)
    assert info["n_train"] == int(len(incidents) * 0.8)
    assert 0.0 <= info["test_positive_rate"] <= 1.0
    assert set(metrics) == METRIC_KEYS


@pytest.mark.parametrize("kind", ["baseline", "improved"])
def test_model_learns_better_than_chance(incidents, kind):
    """Sanity floor: with a clear signal in the data, ROC-AUC must beat 0.5 by a margin."""
    _, metrics, _ = fit_and_evaluate(incidents, kind)
    assert metrics["roc_auc"] > 0.65


def test_training_is_reproducible(incidents):
    _, m1, _ = fit_and_evaluate(incidents, "improved")
    _, m2, _ = fit_and_evaluate(incidents, "improved")
    assert m1 == m2