import numpy as np
import pandas as pd

from src.drift import drift_report, psi
from tests.test_model import make_incidents


def test_identical_samples_have_zero_psi():
    s = pd.Series(np.random.default_rng(0).normal(size=1000))
    assert psi(s, s) < 1e-6


def test_same_distribution_is_stable():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(size=5000))
    assert psi(a, b) < 0.1


def test_shifted_numeric_feature_is_flagged():
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(2, 1, 5000))
    assert psi(a, b) > 0.25


def test_shifted_categorical_feature_is_flagged():
    a = pd.Series(["x"] * 900 + ["y"] * 100, dtype=object)
    b = pd.Series(["x"] * 300 + ["y"] * 700, dtype=object)
    assert psi(a, b) > 0.25


def test_new_category_does_not_crash():
    a = pd.Series(["x"] * 500 + ["y"] * 500, dtype=object)
    b = pd.Series(["x"] * 400 + ["y"] * 400 + ["brand new"] * 200, dtype=object)
    assert psi(a, b) >= 0


def test_report_flags_only_the_drifted_feature():
    ref = make_incidents(2000, seed=1)
    cur = make_incidents(2000, seed=2)
    assert (drift_report(ref, cur)["status"] != "drift").all()
    cur["priority"] = 1                       # every new ticket is now P1
    report = drift_report(ref, cur).set_index("feature")
    assert report.loc["priority", "status"] == "drift"
    assert report.loc["weekday", "status"] == "ok"


def test_high_cardinality_text_feature_works():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.choice([f"user{i}" for i in range(300)], 3000))
    b = pd.Series(rng.choice([f"user{i}" for i in range(300)], 3000))
    assert psi(a, b) < 0.1