"""Tests for the regression gate (src/check_regression.py)."""
import json

from src.check_regression import check, main

GATE = {"min_roc_auc": 0.75, "min_f1": 0.75, "max_drop": 0.02,
        "reference": {"roc_auc": 0.8091, "f1": 0.8011}}


def test_registered_model_passes():
    assert check({"roc_auc": 0.8091, "f1": 0.8011}, GATE) == []


def test_small_dip_is_tolerated():
    assert check({"roc_auc": 0.795, "f1": 0.790}, GATE) == []


def test_below_floor_fails():
    failures = check({"roc_auc": 0.70, "f1": 0.80}, GATE)
    assert any("roc_auc" in m and "minimum" in m for m in failures)


def test_drop_from_registered_model_fails():
    # above the 0.75 floor, but more than 0.02 below the registered 0.8091
    failures = check({"roc_auc": 0.78, "f1": 0.80}, GATE)
    assert any("registered model" in m for m in failures)


def test_missing_metric_fails():
    assert check({"f1": 0.80}, GATE) == ["roc_auc: missing from metrics"]


def test_cli_exit_codes(tmp_path):
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(GATE))
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"roc_auc": 0.81, "f1": 0.80}))
    bad.write_text(json.dumps({"roc_auc": 0.60, "f1": 0.60}))
    assert main(str(good), str(gate)) == 0
    assert main(str(bad), str(gate)) == 1