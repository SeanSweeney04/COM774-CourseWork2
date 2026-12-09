from src.retrain import retrain
from tests.test_model import make_incidents

GATE = {"min_roc_auc": 0.5, "min_f1": 0.5, "max_drop": 0.05,
        "reference": {"roc_auc": 0.0, "f1": 0.0}}      # reference is replaced by the champion


def test_result_has_both_models_and_a_decision():
    r = retrain(make_incidents(1500), GATE, "baseline")
    assert {"champion", "challenger", "promote", "failures"} <= set(r)
    assert r["promote"] == (r["failures"] == [])
    assert r["n_holdout"] == 150


def test_impossible_floor_keeps_the_champion():
    strict = {**GATE, "min_roc_auc": 0.999}
    r = retrain(make_incidents(1500), strict, "baseline")
    assert r["promote"] is False and r["failures"]