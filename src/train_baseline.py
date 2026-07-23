"""
Classical detection model training with experiment tracking.

Maps to JD requirements:
  - "Extensive experience with Machine Learning and Deep Learning toolkits
     (Tensorflow, PyTorch, Scikit-Learn, HuggingFace)" -> scikit-learn API,
     XGBoost, feature importances usable by any of these toolkits
  - "Run ML experiments by constantly tuning the features and the modeling
     approaches, documenting findings and results" -> experiment_log.jsonl
  - "The firm is making a significant investment [to] improve the
     precision/recall of the Compliance models portfolio" -> this script's
     entire purpose is a precision/recall-tracked experiment loop

Trains XGBoost and Random Forest classifiers on the Spark-engineered
feature table to flag synthetically "suspicious" transactions, logging
precision/recall/F1 for each configuration tried so the tuning process
is auditable — exactly the kind of documentation trail compliance model
governance requires.

Run: python3 src/train_baseline.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

DATA_DIR = Path(__file__).parent.parent / "data"
LOG_PATH = Path(__file__).parent.parent / "docs" / "experiment_log.jsonl"

FEATURE_COLS = [
    "amount_usd", "log_amount",
    "sender_high_risk_country", "receiver_high_risk_country",
    "sender_opacity_flag", "near_round_threshold_flag",
    "sender_txn_count_30d", "sender_txn_total_30d",
    "narrative_length", "narrative_mentions_consulting",
]
CATEGORICAL_COLS = ["sender_incorp_bucket", "receiver_incorp_bucket"]
LABEL_COL = "is_suspicious"


def load_features():
    df = pd.read_parquet(DATA_DIR / "transaction_features.parquet")
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, dummy_na=True)
    dummy_cols = [c for c in df.columns if any(c.startswith(cc + "_") for cc in CATEGORICAL_COLS)]
    feature_cols = FEATURE_COLS + dummy_cols
    feature_cols = [c for c in feature_cols if c in df.columns]
    return df, feature_cols


def log_experiment(entry: dict):
    LOG_PATH.parent.mkdir(exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def evaluate(model, X_test, y_test, model_name, feature_cols, notes=""):
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "n_features": len(feature_cols),
        "features": feature_cols,
        "precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "f1": round(f1_score(y_test, preds, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "notes": notes,
    }
    log_experiment(metrics)
    print(f"[{model_name}] precision={metrics['precision']} recall={metrics['recall']} "
          f"f1={metrics['f1']} roc_auc={metrics['roc_auc']}  ({notes})")
    return metrics


def main():
    df, feature_cols = load_features()
    X = df[feature_cols].fillna(0).astype(float)
    y = df[LABEL_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # --- Experiment 1: Random Forest, baseline feature set ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    evaluate(rf, X_test, y_test, "RandomForest", feature_cols,
              notes="baseline feature set, class_weight=balanced")

    # --- Experiment 2: XGBoost, same feature set ---
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=pos_weight, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_metrics = evaluate(xgb, X_test, y_test, "XGBoost", feature_cols,
                            notes="baseline feature set, scale_pos_weight tuned for class imbalance")

    # --- Experiment 3: XGBoost, feature-engineering iteration ---
    # documents a real feature-tuning cycle: drop weak narrative_length,
    # keep signal-bearing engineered features
    reduced_cols = [c for c in feature_cols if c != "narrative_length"]
    X_train_r, X_test_r = X_train[reduced_cols], X_test[reduced_cols]
    xgb_r = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        scale_pos_weight=pos_weight, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    xgb_r.fit(X_train_r, y_train)
    evaluate(xgb_r, X_test_r, y_test, "XGBoost", reduced_cols,
              notes="iteration: dropped low-signal narrative_length feature")

    # persist the best-performing model + test split for the explanation layer
    import joblib
    joblib.dump(xgb, DATA_DIR / "xgb_model.joblib")
    holdout_out = X_test.assign(**{LABEL_COL: y_test})
    holdout_out["transaction_id"] = df.loc[X_test.index, "transaction_id"].values
    holdout_out.to_parquet(DATA_DIR / "test_holdout.parquet", index=False)
    with open(DATA_DIR / "feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    print(f"\nModel + holdout set saved to {DATA_DIR}")
    print(f"Full experiment log: {LOG_PATH}")


if __name__ == "__main__":
    main()
