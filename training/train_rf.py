"""
train_rf.py
-----------
Train a Random Forest classifier on the Cowrie + IoT sensor dataset.

Outputs:
    ../models/rf_attack_model.pkl       – trained model
    ../models/rf_label_encoder.pkl      – label encoder
    ../models/rf_norm_stats.pkl         – normalisation stats (min/max)

Run:
    cd training
    python train_rf.py
"""

import os
import sys
import json
import joblib
import numpy as np
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preprocess import prepare_dataset

# ── Paths ─────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

RF_MODEL_PATH    = os.path.join(MODEL_DIR, "rf_attack_model.pkl")
ENCODER_PATH     = os.path.join(MODEL_DIR, "rf_label_encoder.pkl")
NORM_STATS_PATH  = os.path.join(MODEL_DIR, "rf_norm_stats.pkl")
METRICS_PATH     = os.path.join(MODEL_DIR, "rf_metrics.json")

# ── Hyperparameters ───────────────────────────────────────────────────
N_ESTIMATORS   = 200
MAX_DEPTH      = 20
MIN_SAMPLES_SPLIT = 5
RANDOM_STATE   = 42


def train():
    print("=" * 60)
    print("  Random Forest Training — IoT Honeypot Attack Detector")
    print("=" * 60)

    # 1. Load & preprocess
    print("\n[1/4] Loading and preprocessing data …")
    X_train, X_test, y_train, y_test, le, norm_stats = prepare_dataset()
    print(f"       Train: {X_train.shape}  |  Test: {X_test.shape}")
    print(f"       Classes: {list(le.classes_)}")

    # 2. Train
    print(f"\n[2/4] Training Random Forest (n_estimators={N_ESTIMATORS}) …")
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    print("       ✓ Training complete")

    # 3. Evaluate
    print("\n[3/4] Evaluating on test set …")
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=le.classes_,
                                   output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"       Accuracy : {acc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=le.classes_)}")
    print("Confusion Matrix:")
    print(cm)

    # Feature importance (top 5)
    importances = rf.feature_importances_
    from utils.feature_engineering import FEATURE_NAMES
    feat_imp = sorted(zip(FEATURE_NAMES[:len(importances)], importances),
                      key=lambda x: x[1], reverse=True)
    print("\nTop-5 Feature Importances:")
    for name, imp in feat_imp[:5]:
        print(f"  {name:30s}  {imp:.4f}")

    # 4. Save artefacts
    print("\n[4/4] Saving artefacts …")
    joblib.dump(rf, RF_MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)
    joblib.dump(norm_stats, NORM_STATS_PATH)

    metrics = {
        "model": "RandomForest",
        "accuracy": round(acc, 4),
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "timestamp": datetime.now().isoformat(),
        "classification_report": report,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"       ✓ Model  → {RF_MODEL_PATH}")
    print(f"       ✓ Encoder→ {ENCODER_PATH}")
    print(f"       ✓ Stats  → {NORM_STATS_PATH}")
    print(f"       ✓ Metrics→ {METRICS_PATH}")
    print("\n✅ Random Forest training pipeline complete.\n")


if __name__ == "__main__":
    train()
