import pandas as pd
import pytest

from src.clean import CAT_COLS, clean_incidents, time_split


def make_raw() -> pd.DataFrame:
    """Raw log rows (all strings, '?' for missing), as read by load_raw.

    INC1: 2 events, resolved, met SLA.      INC2: 2 events, resolved, missed SLA.
    INC3: never resolved (resolved_at '?').  INC4: resolved before it opened.
    """
    base = dict(caller_id="Caller 1", opened_by="Opened by 1", location="Location 1",
                category="Category 1", subcategory="Subcategory 1", u_symptom="Symptom 1",
                assignment_group="Group 1", assigned_to="?",
                impact="2 - Medium", urgency="2 - Medium", priority="3 - Moderate")
    rows = [
        # number, sys_mod_count, made_sla, opened_at, resolved_at, overrides
        ("INC1", "0", "false", "29/02/2016 01:16", "?", {}),
        ("INC1", "1", "true", "29/02/2016 01:16", "29/02/2016 03:16", {"assigned_to": "Person 1"}),
        ("INC2", "0", "false", "01/03/2016 10:00", "?", {}),
        ("INC2", "1", "false", "01/03/2016 10:00", "01/03/2016 20:00", {}),
        ("INC3", "0", "false", "02/03/2016 09:00", "?", {}),
        ("INC4", "0", "true", "03/03/2016 09:00", "?", {}),
        ("INC4", "1", "true", "03/03/2016 09:00", "03/03/2016 08:00", {}),
    ]
    return pd.DataFrame([
        {**base, "number": n, "sys_mod_count": s, "made_sla": m,
         "opened_at": o, "resolved_at": r, **extra}
        for n, s, m, o, r, extra in rows
    ])


@pytest.fixture
def inc() -> pd.DataFrame:
    return clean_incidents(make_raw())


def test_one_row_per_incident(inc):
    assert inc["number"].is_unique


def test_unresolved_and_negative_duration_removed(inc):
    # INC3 never resolved, INC4 resolved before opening -> only INC1 and INC2 remain
    assert sorted(inc["number"]) == ["INC1", "INC2"]
    assert (inc["resolution_hours"] >= 0).all()


def test_target_comes_from_last_event(inc):
    by_id = inc.set_index("number")["made_sla"]
    assert bool(by_id["INC1"]) is True      # first event said false, last said true
    assert bool(by_id["INC2"]) is False


def test_features_come_from_first_event(inc):
    # INC1 was unassigned when opened, even though a later event names a person
    row = inc.set_index("number").loc["INC1"]
    assert row["unassigned"] is True or bool(row["unassigned"])
    assert row["assigned_to"] == "Unknown"


def test_no_leakage_columns(inc):
    for leaky in ["resolved_at", "sys_mod_count", "closed_at", "resolved_by"]:
        assert leaky not in inc.columns


def test_no_nulls_in_model_columns(inc):
    assert inc[CAT_COLS].notna().all().all()
    assert inc[["impact", "urgency", "priority", "hour", "weekday"]].notna().all().all()


def test_resolution_hours_and_time_features(inc):
    row = inc.set_index("number").loc["INC1"]
    assert row["resolution_hours"] == pytest.approx(2.0)
    assert row["hour"] == 1 and row["weekday"] == 0      # Mon 29 Feb 2016, 01:16
    assert bool(row["out_of_hours"]) is True              # 01:00 is outside 08-17


def test_ordinals_parsed_to_numbers(inc):
    assert inc["priority"].iloc[0] == 3


def test_time_split_is_chronological(inc):
    train, test = time_split(inc, frac=0.5)
    assert len(train) == 1 and len(test) == 1
    assert train["opened_at"].max() <= test["opened_at"].min()