import argparse
import json
from pathlib import Path

import pandas as pd

from src.model import FEATURES, fit_and_evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["baseline", "improved"], default="baseline")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out", default="metrics.json")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--azure", action="store_true",
                    help="point MLflow at the Azure ML workspace in ./config.json")
    a = ap.parse_args()

    inc = pd.read_csv(a.data, parse_dates=["opened_at"])
    pipe, metrics, info = fit_and_evaluate(inc, a.model)
    print(json.dumps({**info, **metrics}, indent=2))
    Path(a.out).write_text(json.dumps({"model": a.model, **metrics}, indent=2))

    if a.no_mlflow:
        return

    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    if a.azure:
        from azure.ai.ml import MLClient
        from azure.identity import DefaultAzureCredential
        client = MLClient.from_config(DefaultAzureCredential())
        mlflow.set_tracking_uri(client.workspaces.get(client.workspace_name).mlflow_tracking_uri)
    mlflow.set_experiment("incident-sla")

    with mlflow.start_run(run_name=a.run_name or a.model):
        clf_params = pipe.named_steps["clf"].get_params()   # the model's own hyperparameters
        mlflow.log_params({"model": a.model, "split": "time 80/20", **info,
                           **{f"clf_{k}": v for k, v in clf_params.items()}})
        mlflow.log_metrics(metrics)
        sample = inc[FEATURES].head(5)
        mlflow.sklearn.log_model(pipe, artifact_path="model",
                                 signature=infer_signature(sample, pipe.predict(sample)),
                                 input_example=sample)
        mlflow.log_artifact(a.out)


if __name__ == "__main__":
    main()