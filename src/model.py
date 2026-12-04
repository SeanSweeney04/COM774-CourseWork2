import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clean import CAT_COLS, time_split

NUM_COLS = ["impact", "urgency", "priority", "hour", "weekday"]
FLAG_COLS = ["unassigned", "no_group", "out_of_hours"]
FEATURES = CAT_COLS + NUM_COLS + FLAG_COLS
TARGET = "made_sla"


def build_pipeline(kind: str) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist"), CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
        ("flags", "passthrough", FLAG_COLS),
    ])
    if kind == "baseline":        # iteration 1
        clf = LogisticRegression(max_iter=1000)
    elif kind == "improved":      # iteration 2
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                     class_weight="balanced", n_jobs=-1, random_state=0)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def fit_and_evaluate(inc: pd.DataFrame, kind: str):
    train, test = time_split(inc)
    pipe = build_pipeline(kind)
    pipe.fit(train[FEATURES], train[TARGET])
    metrics = evaluate(pipe, test[FEATURES], test[TARGET])
    info = {"n_train": len(train), "n_test": len(test),
            "test_positive_rate": float(test[TARGET].mean())}
    return pipe, metrics, info
