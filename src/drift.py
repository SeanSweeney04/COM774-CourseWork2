import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.clean import CAT_COLS, time_split
from src.model import FEATURES

WARN, DRIFT = 0.1, 0.25
EPS = 1e-4


def _shares(counts: pd.Series, categories) -> np.ndarray:
    share = counts.reindex(categories).fillna(0).to_numpy(dtype=float)
    return np.clip(share / share.sum(), EPS, None)


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI between two samples of one feature."""
    is_text = not pd.api.types.is_numeric_dtype(reference)
    if is_text or reference.nunique() <= bins:
        ref_vals, cur_vals = reference.astype(str), current.astype(str)
        if is_text:                          # lump rare categories (< 1%) together
            keep = ref_vals.value_counts(normalize=True)
            keep = set(keep[keep >= 0.01].index)
            ref_vals = ref_vals.where(ref_vals.isin(keep), "other")
            cur_vals = cur_vals.where(cur_vals.isin(keep), "other")
        cats = sorted(set(ref_vals) | set(cur_vals))
        p = _shares(ref_vals.value_counts(), cats)
        q = _shares(cur_vals.value_counts(), cats)
    else:                                    # numeric: bins from the reference quantiles
        edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        p = _shares(pd.cut(reference, edges).value_counts(), pd.cut(reference, edges).cat.categories)
        q = _shares(pd.cut(current, edges).value_counts(), pd.cut(reference, edges).cat.categories)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        value = psi(reference[col], current[col])
        status = "drift" if value >= DRIFT else "watch" if value >= WARN else "ok"
        rows.append({"feature": col, "psi": round(value, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--out", default="drift_report.json")
    ap.add_argument("--simulate", action="store_true",
                    help="shift the newest incidents (more P1 tickets, more night-time) to demo drift")
    a = ap.parse_args(argv)

    inc = pd.read_csv(a.data, parse_dates=["opened_at"])
    reference, current = time_split(inc)
    current = current.copy()
    if a.simulate:
        current.loc[current.sample(frac=0.5, random_state=0).index, "priority"] = 1
        current.loc[current.sample(frac=0.4, random_state=1).index, "hour"] = 3

    report = drift_report(reference, current)
    print(report.to_string(index=False))
    drifted = report.loc[report["status"] == "drift", "feature"].tolist()
    with open(a.out, "w") as f:
        json.dump({"drifted_features": drifted, "report": report.to_dict("records")}, f, indent=2)
    if drifted:
        print(f"\nDRIFT DETECTED in: {', '.join(drifted)} -> retrain the model")
        return 1
    print("\nNo significant drift.")
    return 0


if __name__ == "__main__":
    sys.exit(main())