import argparse
import json
import sys

import pandas as pd

from src.check_regression import check
from src.clean import time_split
from src.drift import drift_report
from src.model import FEATURES, TARGET, build_pipeline, evaluate


def retrain(inc: pd.DataFrame, gate: dict, kind: str = "improved") -> dict:
    inc = inc.sort_values("opened_at", kind="stable")
    cut80, cut90 = int(len(inc) * 0.8), int(len(inc) * 0.9)
    holdout = inc.iloc[cut90:]

    scores = {}
    for name, train in {"champion": inc.iloc[:cut80], "challenger": inc.iloc[:cut90]}.items():
        pipe = build_pipeline(kind)
        pipe.fit(train[FEATURES], train[TARGET])
        scores[name] = evaluate(pipe, holdout[FEATURES], holdout[TARGET])

    # gate the challenger against the champion measured on the same hold-out
    live_gate = {**gate, "reference": {k: scores["champion"][k] for k in ("roc_auc", "f1")}}
    failures = check(scores["challenger"], live_gate)
    return {"model": kind, "n_holdout": len(holdout), **scores,
            "failures": failures, "promote": not failures}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--model", default="improved", choices=["baseline", "improved"])
    ap.add_argument("--gate", default="quality_gate.json")
    ap.add_argument("--out", default="retrain_report.json")
    ap.add_argument("--force", action="store_true", help="retrain even if no drift is found")
    a = ap.parse_args(argv)

    inc = pd.read_csv(a.data, parse_dates=["opened_at"])
    train, test = time_split(inc)
    drifted = drift_report(train, test).query("status == 'drift'")["feature"].tolist()
    print("Drift found in:", drifted or "none")
    if not drifted and not a.force:
        print("No drift, so no retraining needed.")
        return 0

    with open(a.gate) as f:
        gate = json.load(f)
    result = retrain(inc, gate, a.model)
    result["drifted_features"] = drifted
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)

    for who in ("champion", "challenger"):
        s = result[who]
        print(f"{who:>10}: roc_auc={s['roc_auc']:.4f}  f1={s['f1']:.4f}")
    if result["promote"]:
        print("PROMOTE: challenger passed the gate -> register it as a new model version.")
        return 0
    print("KEEP CHAMPION: challenger failed the gate")
    for msg in result["failures"]:
        print(" -", msg)
    return 1


if __name__ == "__main__":
    sys.exit(main())