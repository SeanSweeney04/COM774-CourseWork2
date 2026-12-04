import sys

import pandas as pd

# Columns known at the moment an incident is opened (no leakage).
CAT_COLS = ["caller_id", "opened_by", "location", "category", "subcategory",
            "u_symptom", "assignment_group", "assigned_to"]
ORDINAL_COLS = ["impact", "urgency", "priority"]
RAW_NEEDED = ["number", "sys_mod_count", "made_sla", "opened_at", "resolved_at",
              *CAT_COLS, *ORDINAL_COLS]


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_incidents(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[RAW_NEEDED].replace("?", pd.NA)            # step 1: '?' -> real nulls

    # step 2: data types
    df["made_sla"] = df["made_sla"].str.lower().map({"true": True, "false": False})
    for c in ORDINAL_COLS:
        df[c] = pd.to_numeric(df[c].str.extract(r"^(\d+)")[0], errors="coerce")
    df["sys_mod_count"] = pd.to_numeric(df["sys_mod_count"], errors="coerce")
    for c in ["opened_at", "resolved_at"]:
        df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")

    # step 6: one row per incident. Features = first event, target = last event
    df = df.sort_values(["number", "sys_mod_count"], kind="stable")
    first = df.drop_duplicates("number", keep="first")
    last = df.drop_duplicates("number", keep="last").set_index("number")
    inc = first.drop(columns=["sys_mod_count", "made_sla", "resolved_at"]).copy()
    inc["made_sla"] = inc["number"].map(last["made_sla"])
    resolved = inc["number"].map(last["resolved_at"])
    inc["resolution_hours"] = (resolved - inc["opened_at"]).dt.total_seconds() / 3600

    # step 7: flags for 'not yet assigned', then 'Unknown' for other gaps
    inc["unassigned"] = inc["assigned_to"].isna()
    inc["no_group"] = inc["assignment_group"].isna()
    inc[CAT_COLS] = inc[CAT_COLS].astype(object).fillna("Unknown")

    # step 8: drop never-resolved or impossible durations
    bad = inc["resolution_hours"].isna() | (inc["resolution_hours"] < 0) | inc["made_sla"].isna()
    inc = inc[~bad].copy()

    # step 10: features from the opening time
    inc["hour"] = inc["opened_at"].dt.hour
    inc["weekday"] = inc["opened_at"].dt.dayofweek
    inc["out_of_hours"] = (~inc["hour"].between(8, 17)) | (inc["weekday"] >= 5)
    inc["made_sla"] = inc["made_sla"].astype(bool)
    return inc.reset_index(drop=True)


def time_split(inc: pd.DataFrame, frac: float = 0.8):
    """Oldest `frac` of incidents train, newest test (no shuffling)."""
    inc = inc.sort_values("opened_at", kind="stable")
    cut = int(len(inc) * frac)
    return inc.iloc[:cut], inc.iloc[cut:]


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    out = clean_incidents(load_raw(src))
    out.to_csv(dst, index=False)
    print(f"{len(out):,} incidents written to {dst}")