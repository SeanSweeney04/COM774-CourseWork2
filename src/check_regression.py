import json
import sys

GATED = ["roc_auc", "f1"]


def check(metrics: dict, gate: dict) -> list:
    """Return a list of failure messages (empty list = the model passes)."""
    failures = []
    for name in GATED:
        if name not in metrics:
            failures.append(f"{name}: missing from metrics")
            continue
        value = metrics[name]
        floor = gate[f"min_{name}"]
        if value < floor:
            failures.append(f"{name}: {value:.4f} is below the minimum {floor:.4f}")
        ref = gate["reference"][name]
        if value < ref - gate["max_drop"]:
            failures.append(f"{name}: {value:.4f} is more than {gate['max_drop']:.2f} "
                            f"below the registered model ({ref:.4f})")
    return failures


def main(metrics_path: str, gate_path: str) -> int:
    with open(metrics_path) as f:
        metrics = json.load(f)
    with open(gate_path) as f:
        gate = json.load(f)
    failures = check(metrics, gate)
    if failures:
        print("REGRESSION GATE FAILED")
        for msg in failures:
            print(" -", msg)
        return 1
    print("Regression gate passed:", {k: round(metrics[k], 4) for k in GATED})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))