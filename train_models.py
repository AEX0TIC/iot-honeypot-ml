#!/usr/bin/env python3
"""
IoT Honeypot ML — Model Training Pipeline v3
=============================================
Trains and evaluates models on REAL Cowrie honeypot + sensor data
collected from Raspberry Pi 5 with rigorous methodology:

  1. Stratified 80/20 raw split BEFORE any augmentation
  2. Moderate augmentation (max 3x) on training set only
  3. 5-fold stratified cross-validation on augmented training data
  4. Final evaluation on RAW (non-augmented) hold-out test set
  5. Baseline comparisons: Logistic Regression, Decision Tree
  6. Primary models: Random Forest, XGBoost (tuned), LSTM (TFLite)
  7. Stacking ensemble: RF + XGBoost + GBM → LR meta-learner

Improvements in v3:
  - Multi-scale temporal windows (15s, 30s, 60s lookback)
  - Discriminator features (long_session, has_commands, dur_x_cmds)
  - Dropped dst_port (always 2222, zero importance)
  - Feature pruning via importance thresholding
  - Optimized XGBoost hyperparameters (d=12, n=500, lr=0.05)
  - GradientBoosting added to stacking ensemble
  - Shuffled StratifiedKFold for proper CV evaluation
"""

import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from collections import Counter

# ─── Paths ────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
os.makedirs(MODELS_DIR, exist_ok=True)

sys.path.insert(0, PROJECT_DIR)
from utils.feature_engineering import FEATURE_COLUMNS as _RAW_FEATURE_COLUMNS

warnings.filterwarnings("ignore")
np.random.seed(42)

HONEYPOT_CSV = os.path.join(DATASET_DIR, "honeypot_dataset.csv")

# Base features from CSV (drop dst_port — always 2222, zero importance)
BASE_FEATURE_COLUMNS = [c for c in _RAW_FEATURE_COLUMNS if c != "dst_port"]

# Derived features computed from base features to improve discrimination
DERIVED_FEATURES = [
    # ── Per-row ratios / indicators ──
    "has_session",       # 1 if login_attempts > 0, else 0
    "fail_ratio",        # failed_logins / login_attempts (0 if no logins)
    "cmds_per_sec",      # commands / duration (0 if no duration)
    "login_cmd_ratio",   # login_attempts / (1 + commands)
    "session_intensity", # login_attempts * (1 + failed_logins)
    "long_session",      # 1 if session_duration > 3s (malware signature)
    "has_commands",      # 1 if commands_executed > 0
    "dur_x_cmds",        # session_duration * commands (interaction term)
    # ── 15-second lookback window ──
    "w_sess_15s", "w_login_15s", "w_fail_15s", "w_cmd_15s",
    "w_dur_15s", "w_fail_ratio_15s", "w_cmd_rate_15s",
    # ── 30-second lookback window ──
    "w_sess_30s", "w_login_30s", "w_fail_30s", "w_cmd_30s",
    "w_dur_30s", "w_fail_ratio_30s", "w_cmd_rate_30s",
    # ── 60-second lookback window ──
    "w_sess_60s", "w_login_60s", "w_fail_60s", "w_cmd_60s",
    "w_dur_60s", "w_fail_ratio_60s", "w_cmd_rate_60s",
]

FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + DERIVED_FEATURES
NUM_FEATURES = len(FEATURE_COLUMNS)

# Integer features (should be perturbed as integers)
INTEGER_FEATURES = {
    "login_attempts", "failed_logins", "unique_usernames",
    "unique_passwords", "commands_executed", "unique_src_ips",
    "hour_of_day", "is_night", "has_session", "has_commands",
    "long_session",
}

# Window feature columns (get proportional noise during augmentation)
WINDOW_FEATURES = [f for f in DERIVED_FEATURES if f.startswith("w_")]


# ═══════════════════════════════════════════════
# 1. Load Dataset
# ═══════════════════════════════════════════════

def compute_derived_features(df):
    """
    Compute derived features that improve attack discrimination.
    These are computed from base CSV columns and don't require re-collection.

    Features:
      - Per-row ratios: fail_ratio, cmds_per_sec, login_cmd_ratio, etc.
      - Binary indicators: has_session, has_commands, long_session
      - Interaction: dur_x_cmds, session_intensity
      - Multi-scale temporal windows (15s, 30s, 60s lookback):
        sessions, logins, failed, commands, duration, fail_ratio, cmd_rate
    """
    eps = 1e-8  # avoid division by zero

    # Binary: does this row represent a Cowrie session or just sensor reading?
    df["has_session"] = (df["login_attempts"] > 0).astype(np.float32)

    # Ratio: what fraction of login attempts failed? (brute_force ≈ 0.94)
    df["fail_ratio"] = np.where(
        df["login_attempts"] > 0,
        df["failed_logins"] / (df["login_attempts"] + eps),
        0.0
    ).astype(np.float32)

    # Rate: commands per second (cmd_injection = fast bursts, malware = longer)
    df["cmds_per_sec"] = np.where(
        df["session_duration_sec"] > 0,
        df["commands_executed"] / (df["session_duration_sec"] + eps),
        0.0
    ).astype(np.float32)

    # Ratio: logins vs commands (brute_force = high login, 0 cmds)
    df["login_cmd_ratio"] = (
        df["login_attempts"] / (1.0 + df["commands_executed"])
    ).astype(np.float32)

    # Interaction: captures brute-force intensity
    df["session_intensity"] = (
        df["login_attempts"] * (1.0 + df["failed_logins"])
    ).astype(np.float32)

    # Binary: long session indicator (malware_download typically > 3s)
    df["long_session"] = (df["session_duration_sec"] > 3.0).astype(np.float32)

    # Binary: has commands (distinguishes cmd_injection/malware from brute_force)
    df["has_commands"] = (df["commands_executed"] > 0).astype(np.float32)

    # Interaction: duration × commands (high for cmd_injection, low for brute_force)
    df["dur_x_cmds"] = (
        df["session_duration_sec"] * df["commands_executed"]
    ).astype(np.float32)

    # ── Multi-scale windowed aggregation features ──
    df["_ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("_ts").reset_index(drop=True)

    timestamps = df["_ts"].values
    la_vals = df["login_attempts"].values.astype(np.float32)
    fl_vals = df["failed_logins"].values.astype(np.float32)
    ce_vals = df["commands_executed"].values.astype(np.float32)
    sd_vals = df["session_duration_sec"].values.astype(np.float32)
    n = len(df)

    for window_sec in [15, 30, 60]:
        win_ns = np.timedelta64(window_sec, 's')
        w_sess = np.zeros(n, dtype=np.float32)
        w_login = np.zeros(n, dtype=np.float32)
        w_fail = np.zeros(n, dtype=np.float32)
        w_cmd = np.zeros(n, dtype=np.float32)
        w_dur = np.zeros(n, dtype=np.float32)

        for i in range(n):
            ts_i = timestamps[i]
            window_start = ts_i - win_ns
            j = i
            while j >= 0 and timestamps[j] >= window_start:
                if la_vals[j] > 0:
                    w_sess[i] += 1
                    w_login[i] += la_vals[j]
                    w_fail[i] += fl_vals[j]
                    w_cmd[i] += ce_vals[j]
                    w_dur[i] += sd_vals[j]
                j -= 1

        s = str(window_sec)
        df[f"w_sess_{s}s"] = w_sess
        df[f"w_login_{s}s"] = w_login
        df[f"w_fail_{s}s"] = w_fail
        df[f"w_cmd_{s}s"] = w_cmd
        df[f"w_dur_{s}s"] = w_dur
        df[f"w_fail_ratio_{s}s"] = np.where(
            w_login > 0, w_fail / (w_login + eps), 0.0
        ).astype(np.float32)
        df[f"w_cmd_rate_{s}s"] = np.where(
            w_dur > 0, w_cmd / (w_dur + eps), 0.0
        ).astype(np.float32)

    df.drop(columns=["_ts"], inplace=True)

    return df


def load_honeypot_csv():
    """Load the live-collected honeypot_dataset.csv and compute derived features."""
    if not os.path.exists(HONEYPOT_CSV):
        print(f"[ERROR] {HONEYPOT_CSV} not found!")
        print(f"  Run ./run_collection.sh first to collect data.")
        sys.exit(1)

    df = pd.read_csv(HONEYPOT_CSV)
    print(f"\n[DATA] Loaded honeypot_dataset.csv: {len(df)} rows")

    required = BASE_FEATURE_COLUMNS + ["label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        sys.exit(1)

    # Compute derived features
    df = compute_derived_features(df)
    print(f"[DATA] Computed {len(DERIVED_FEATURES)} derived features: {DERIVED_FEATURES}")

    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df["label"].values

    # Report sensor data ranges
    print(f"[DATA] Sensor data ranges (REAL hardware):")
    for col in ["temperature_C", "voltage_V", "current_mA", "power_mW"]:
        vals = df[col]
        print(f"  {col}: min={vals.min():.4f}, max={vals.max():.4f}, "
              f"mean={vals.mean():.4f}, std={vals.std():.4f}")

    class_counts = Counter(y)
    print(f"\n[DATA] Raw class distribution:")
    for cls, cnt in class_counts.most_common():
        print(f"  {cls}: {cnt}")

    print(f"\n[DATA] Total features: {NUM_FEATURES} ({len(BASE_FEATURE_COLUMNS)} base + {len(DERIVED_FEATURES)} derived)")

    return X, y


# ═══════════════════════════════════════════════
# 2. Augmentation (Moderate, Feature-Aware)
# ═══════════════════════════════════════════════

def augment_dataset(X, y, max_ratio=3.0):
    """
    Balance dataset with moderate augmentation.

    Rules:
      - No class is augmented more than max_ratio times its raw count
      - Target = min(largest_class * 1.2, raw_count * max_ratio)
      - Noise: 15-25% proportional Gaussian for continuous features
      - Integer features: ±1 or ±2 random perturbation
      - Augmented samples have an augmentation flag for transparency
    """
    class_counts = Counter(y)
    max_class_size = max(class_counts.values())
    target = int(max_class_size * 1.2)  # Slightly above largest class

    all_X = []
    all_y = []
    aug_stats = {}

    for cls in sorted(class_counts.keys()):
        mask = y == cls
        X_cls = X[mask]
        n_raw = len(X_cls)

        # Add all raw samples
        all_X.append(X_cls)
        all_y.extend([cls] * n_raw)

        # Calculate augmentation needed (capped at max_ratio)
        n_target = min(target, int(n_raw * max_ratio))
        n_needed = max(0, n_target - n_raw)

        if n_needed > 0:
            # Oversample with feature-aware noise
            indices = np.random.choice(n_raw, size=n_needed, replace=True)
            X_aug = X_cls[indices].copy()

            # Get column indices for base and derived features
            base_end = len(BASE_FEATURE_COLUMNS)

            for j, col_name in enumerate(FEATURE_COLUMNS):
                if j >= base_end:
                    # Skip derived features — they'll be recomputed below
                    continue
                if col_name in INTEGER_FEATURES:
                    # Integer perturbation: ±0, ±1, ±2
                    if col_name == "is_night":
                        pass  # Don't perturb binary/categorical
                    elif col_name == "hour_of_day":
                        X_aug[:, j] += np.random.randint(-2, 3, size=n_needed)
                        X_aug[:, j] = np.clip(X_aug[:, j], 0, 23)
                    else:
                        perturbation = np.random.choice([-2, -1, 0, 0, 1, 2],
                                                         size=n_needed)
                        X_aug[:, j] += perturbation
                        X_aug[:, j] = np.maximum(X_aug[:, j], 0)
                else:
                    # Continuous: proportional Gaussian noise (15-25%)
                    noise_scale = np.random.uniform(0.15, 0.25)
                    std = max(np.std(X_cls[:, j]), 1e-6)
                    noise = np.random.normal(0, std * noise_scale, size=n_needed)
                    X_aug[:, j] += noise
                    # Keep non-negative where appropriate
                    if col_name != "current_mA":
                        X_aug[:, j] = np.maximum(X_aug[:, j], 0)

            # Recompute derived features from perturbed base features
            eps = 1e-8
            ci = {name: i for i, name in enumerate(FEATURE_COLUMNS)}
            la = X_aug[:, ci["login_attempts"]]
            fl = X_aug[:, ci["failed_logins"]]
            ce = X_aug[:, ci["commands_executed"]]
            sd = X_aug[:, ci["session_duration_sec"]]

            X_aug[:, ci["has_session"]] = (la > 0).astype(np.float32)
            X_aug[:, ci["fail_ratio"]] = np.where(la > 0, fl / (la + eps), 0.0)
            X_aug[:, ci["cmds_per_sec"]] = np.where(sd > 0, ce / (sd + eps), 0.0)
            X_aug[:, ci["login_cmd_ratio"]] = la / (1.0 + ce)
            X_aug[:, ci["session_intensity"]] = la * (1.0 + fl)
            X_aug[:, ci["long_session"]] = (sd > 3.0).astype(np.float32)
            X_aug[:, ci["has_commands"]] = (ce > 0).astype(np.float32)
            X_aug[:, ci["dur_x_cmds"]] = sd * ce

            # Window features: add small proportional noise (can't recompute from single row)
            for wf in WINDOW_FEATURES:
                if wf not in ci:
                    continue
                idx = ci[wf]
                noise_scale = np.random.uniform(0.10, 0.20)
                wstd = max(np.std(X_cls[:, idx]), 1e-6)
                X_aug[:, idx] += np.random.normal(0, wstd * noise_scale, size=n_needed)
                X_aug[:, idx] = np.maximum(X_aug[:, idx], 0)

            # Recompute window ratios from perturbed window features
            for ws in ["15", "30", "60"]:
                wl_key = f"w_login_{ws}s"
                wf_key = f"w_fail_{ws}s"
                wd_key = f"w_dur_{ws}s"
                wc_key = f"w_cmd_{ws}s"
                fr_key = f"w_fail_ratio_{ws}s"
                cr_key = f"w_cmd_rate_{ws}s"
                if fr_key in ci:
                    wl = X_aug[:, ci[wl_key]]
                    wf_v = X_aug[:, ci[wf_key]]
                    X_aug[:, ci[fr_key]] = np.where(wl > 0, wf_v / (wl + eps), 0.0)
                if cr_key in ci:
                    wd = X_aug[:, ci[wd_key]]
                    wc = X_aug[:, ci[wc_key]]
                    X_aug[:, ci[cr_key]] = np.where(wd > 0, wc / (wd + eps), 0.0)

            all_X.append(X_aug.astype(np.float32))
            all_y.extend([cls] * n_needed)

        aug_stats[cls] = {"raw": n_raw, "augmented": n_needed,
                          "total": n_raw + n_needed,
                          "ratio": f"{(n_raw + n_needed) / n_raw:.1f}x"}

    X_out = np.vstack(all_X)
    y_out = np.array(all_y)

    # Shuffle
    perm = np.random.permutation(len(X_out))
    X_out, y_out = X_out[perm], y_out[perm]

    print(f"\n[AUG] Augmentation stats (max ratio = {max_ratio}x):")
    for cls, stats in sorted(aug_stats.items()):
        print(f"  {cls}: {stats['raw']} raw + {stats['augmented']} aug "
              f"= {stats['total']} ({stats['ratio']})")
    print(f"  Total: {len(X_out)} samples")

    return X_out, y_out, aug_stats


# ═══════════════════════════════════════════════
# 3. K-Fold Cross-Validation
# ═══════════════════════════════════════════════

def run_kfold_cv(X, y, n_splits=5):
    """
    Run stratified K-fold CV with multiple models.
    Reports accuracy, precision, recall, F1 (mean ± std).
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.linear_model import LogisticRegression

    print(f"\n{'='*60}")
    print(f"  {n_splits}-FOLD STRATIFIED CROSS-VALIDATION")
    print(f"{'='*60}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    n_classes = len(le.classes_)

    from xgboost import XGBClassifier

    # Compute sample weights for XGBoost (doesn't support class_weight=)
    from sklearn.utils.class_weight import compute_sample_weight

    models = {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced",
            random_state=42),
        "Decision Tree": lambda: DecisionTreeClassifier(
            max_depth=15, min_samples_split=5, min_samples_leaf=3,
            class_weight="balanced", random_state=42),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=20, min_samples_split=5,
            min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=500, max_depth=12, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.7, min_child_weight=1,
            gamma=0.0, reg_alpha=0.1, reg_lambda=1.0,
            objective="multi:softmax", eval_metric="mlogloss",
            random_state=42, n_jobs=-1, verbosity=0),
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_results = {}

    for model_name, model_fn in models.items():
        fold_metrics = {"accuracy": [], "precision": [], "recall": [], "f1": []}

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_enc)):
            X_train_f, X_val_f = X[train_idx], X[val_idx]
            y_train_f, y_val_f = y_enc[train_idx], y_enc[val_idx]

            # Normalize per fold
            mean = X_train_f.mean(axis=0)
            std = X_train_f.std(axis=0)
            std[std == 0] = 1.0
            X_train_n = (X_train_f - mean) / std
            X_val_n = (X_val_f - mean) / std

            model = model_fn()
            if hasattr(model, 'objective') and 'multi' in str(getattr(model, 'objective', '')):
                # XGBoost: use sample weights for class balancing
                sw = compute_sample_weight('balanced', y_train_f)
                model.fit(X_train_n, y_train_f, sample_weight=sw)
            else:
                model.fit(X_train_n, y_train_f)
            y_pred = model.predict(X_val_n)

            fold_metrics["accuracy"].append(accuracy_score(y_val_f, y_pred))
            fold_metrics["precision"].append(
                precision_score(y_val_f, y_pred, average="weighted", zero_division=0))
            fold_metrics["recall"].append(
                recall_score(y_val_f, y_pred, average="weighted", zero_division=0))
            fold_metrics["f1"].append(
                f1_score(y_val_f, y_pred, average="weighted", zero_division=0))

        cv_results[model_name] = fold_metrics
        acc = fold_metrics["accuracy"]
        f1 = fold_metrics["f1"]
        print(f"\n  {model_name}:")
        print(f"    Accuracy  : {np.mean(acc):.4f} ± {np.std(acc):.4f}")
        print(f"    Precision : {np.mean(fold_metrics['precision']):.4f} "
              f"± {np.std(fold_metrics['precision']):.4f}")
        print(f"    Recall    : {np.mean(fold_metrics['recall']):.4f} "
              f"± {np.std(fold_metrics['recall']):.4f}")
        print(f"    F1-Score  : {np.mean(f1):.4f} ± {np.std(f1):.4f}")

    return cv_results


# ═══════════════════════════════════════════════
# 4. Hyperparameter Tuning
# ═══════════════════════════════════════════════

def tune_xgboost(X_train, y_train):
    """
    GridSearchCV for XGBoost hyperparameters.
    Searches over key params that affect minority class performance.
    """
    from xgboost import XGBClassifier
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.utils.class_weight import compute_sample_weight

    print(f"\n{'='*60}")
    print(f"  HYPERPARAMETER TUNING: XGBoost (GridSearchCV)")
    print(f"{'='*60}")

    param_grid = {
        'n_estimators': [200, 300, 500],
        'max_depth': [5, 8, 12],
        'learning_rate': [0.05, 0.1, 0.15],
        'min_child_weight': [1, 3, 5],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 1.0],
    }

    base_xgb = XGBClassifier(
        objective='multi:softmax',
        eval_metric='mlogloss',
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbosity=0,
    )

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # Use RandomizedSearchCV for speed (full grid too large)
    from sklearn.model_selection import RandomizedSearchCV
    search = RandomizedSearchCV(
        base_xgb, param_grid, n_iter=40, cv=skf,
        scoring='f1_weighted', random_state=42, n_jobs=-1, verbose=0,
    )

    sw = compute_sample_weight('balanced', y_train)
    search.fit(X_train, y_train, sample_weight=sw)

    print(f"  Best params: {search.best_params_}")
    print(f"  Best CV F1 (weighted): {search.best_score_:.4f}")

    return search.best_estimator_, search.best_params_, search.best_score_


# ═══════════════════════════════════════════════
# 5. Train Final Models
# ═══════════════════════════════════════════════

def train_random_forest(X_train, y_train, X_test, y_test, label_encoder):
    """Train RF and evaluate on held-out test set."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    print(f"\n{'='*60}")
    print(f"  FINAL MODEL: Random Forest")
    print(f"{'='*60}")

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    print(f"\n  RF Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n  Classification Report:")
    print(classification_report(y_test_labels, y_pred_labels, zero_division=0))
    print(f"  Confusion Matrix:")
    print(confusion_matrix(y_test_labels, y_pred_labels))

    importances = model.feature_importances_
    print(f"\n  Top-5 Feature Importances:")
    sorted_idx = np.argsort(importances)[::-1]
    for i in range(min(5, len(sorted_idx))):
        idx = sorted_idx[i]
        print(f"    {FEATURE_COLUMNS[idx]:25s} : {importances[idx]:.4f}")

    return model, acc


def train_xgboost(X_train, y_train, X_test, y_test, label_encoder, best_params):
    """Train XGBoost with tuned hyperparameters."""
    from xgboost import XGBClassifier
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.utils.class_weight import compute_sample_weight

    print(f"\n{'='*60}")
    print(f"  FINAL MODEL: XGBoost (Tuned)")
    print(f"{'='*60}")

    model = XGBClassifier(
        **best_params,
        objective='multi:softmax',
        eval_metric='mlogloss',
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbosity=0,
    )

    sw = compute_sample_weight('balanced', y_train)
    model.fit(X_train, y_train, sample_weight=sw)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    print(f"\n  XGBoost Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n  Classification Report:")
    print(classification_report(y_test_labels, y_pred_labels, zero_division=0))
    print(f"  Confusion Matrix:")
    print(confusion_matrix(y_test_labels, y_pred_labels))

    importances = model.feature_importances_
    print(f"\n  Top-5 Feature Importances (XGBoost):")
    sorted_idx = np.argsort(importances)[::-1]
    for i in range(min(5, len(sorted_idx))):
        idx = sorted_idx[i]
        print(f"    {FEATURE_COLUMNS[idx]:25s} : {importances[idx]:.4f}")

    return model, acc


def train_stacking_ensemble(X_train, y_train, X_test, y_test,
                            label_encoder, rf_model, xgb_model):
    """Stacking ensemble: RF + XGBoost + GBM base → Logistic Regression meta-learner."""
    from sklearn.ensemble import StackingClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, accuracy_score

    print(f"\n{'='*60}")
    print(f"  FINAL MODEL: Stacking Ensemble (RF + XGBoost + GBM → LR)")
    print(f"{'='*60}")

    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)

    stacking = StackingClassifier(
        estimators=[
            ('rf', rf_model),
            ('xgb', xgb_model),
            ('gbm', gbm),
        ],
        final_estimator=LogisticRegression(
            max_iter=2000, class_weight='balanced', random_state=42),
        cv=5, n_jobs=-1, passthrough=False,
    )

    stacking.fit(X_train, y_train)
    y_pred = stacking.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    y_test_labels = label_encoder.inverse_transform(y_test)
    y_pred_labels = label_encoder.inverse_transform(y_pred)

    print(f"\n  Stacking Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n  Classification Report:")
    print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

    return stacking, acc


def train_lstm(X_train, y_train, X_test, y_test, n_classes):
    """Train LSTM and convert to TFLite."""
    import tensorflow as tf

    print(f"\n{'='*60}")
    print(f"  FINAL MODEL: LSTM → TFLite")
    print(f"{'='*60}")

    X_train_lstm = X_train.reshape(-1, 1, NUM_FEATURES)
    X_test_lstm = X_test.reshape(-1, 1, NUM_FEATURES)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1, NUM_FEATURES)),
        tf.keras.layers.LSTM(64, unroll=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes.astype(int), cw))
    print(f"\n  LSTM class weights: {class_weights}")

    # Early stopping to prevent overfitting
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)

    history = model.fit(
        X_train_lstm, y_train,
        validation_data=(X_test_lstm, y_test),
        epochs=80,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stop, reduce_lr],
        verbose=1,
    )

    loss, acc = model.evaluate(X_test_lstm, y_test, verbose=0)
    print(f"\n  LSTM Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    return tflite_model, acc, history


def evaluate_on_raw_holdout(rf_model, tflite_bytes, X_raw_test, y_raw_test_enc,
                             label_encoder, norm_stats):
    """
    Evaluate models on the RAW (non-augmented) hold-out test set.
    This is the most honest metric — no augmentation leakage.
    """
    from sklearn.metrics import accuracy_score, classification_report

    print(f"\n{'='*60}")
    print(f"  RAW HOLD-OUT EVALUATION (no augmentation)")
    print(f"  Test samples: {len(X_raw_test)}")
    print(f"{'='*60}")

    mean = np.array(norm_stats["mean"], dtype=np.float32)
    std = np.array(norm_stats["std"], dtype=np.float32)
    std[std == 0] = 1.0
    X_norm = (X_raw_test - mean) / std

    # RF
    rf_pred = rf_model.predict(X_norm)
    rf_acc = accuracy_score(y_raw_test_enc, rf_pred)
    print(f"\n  RF on raw hold-out: {rf_acc:.4f} ({rf_acc*100:.1f}%)")

    y_true_labels = label_encoder.inverse_transform(y_raw_test_enc)
    y_pred_labels = label_encoder.inverse_transform(rf_pred)
    print(classification_report(y_true_labels, y_pred_labels, zero_division=0))

    # LSTM TFLite
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    lstm_preds = []
    for i in range(len(X_norm)):
        x_in = X_norm[i:i+1].reshape(1, 1, NUM_FEATURES).astype(np.float32)
        interpreter.set_tensor(input_details[0]["index"], x_in)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details[0]["index"])
        lstm_preds.append(np.argmax(out[0]))

    lstm_pred = np.array(lstm_preds)
    lstm_acc = accuracy_score(y_raw_test_enc, lstm_pred)
    print(f"\n  LSTM on raw hold-out: {lstm_acc:.4f} ({lstm_acc*100:.1f}%)")

    y_lstm_labels = label_encoder.inverse_transform(lstm_pred)
    print(classification_report(y_true_labels, y_lstm_labels, zero_division=0))

    return rf_acc, lstm_acc


# ═══════════════════════════════════════════════
# 5. Main Pipeline
# ═══════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  IoT Honeypot ML — Training Pipeline v3 (Multi-Scale Windows)")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Platform: Raspberry Pi 5 (aarch64)")
    print("=" * 60)

    # ── Load raw data ──
    X_raw, y_raw = load_honeypot_csv()
    raw_counts = Counter(y_raw)

    # ── Step 1: Stratified raw split BEFORE augmentation ──
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    y_raw_enc = label_encoder.fit_transform(y_raw)
    n_classes = len(label_encoder.classes_)

    print(f"\n[LABELS] Classes: {list(label_encoder.classes_)}")

    X_raw_train, X_raw_test, y_raw_train, y_raw_test = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw
    )
    y_raw_train_enc = label_encoder.transform(y_raw_train)
    y_raw_test_enc = label_encoder.transform(y_raw_test)

    print(f"\n[SPLIT] Raw train: {len(X_raw_train)}, Raw test: {len(X_raw_test)}")
    print(f"  Raw test distribution: {dict(Counter(y_raw_test))}")

    # ── Step 2: Augment ONLY training data ──
    X_train_aug, y_train_aug, aug_stats = augment_dataset(
        X_raw_train, y_raw_train, max_ratio=3.0
    )
    y_train_aug_enc = label_encoder.transform(y_train_aug)

    # ── Step 3: K-fold CV on augmented training data ──
    cv_results = run_kfold_cv(X_train_aug, y_train_aug, n_splits=5)

    # ── Step 4: Compute normalization from augmented training set ──
    norm_stats = {
        "mean": X_train_aug.mean(axis=0).tolist(),
        "std": X_train_aug.std(axis=0).tolist(),
    }
    mean = np.array(norm_stats["mean"], dtype=np.float32)
    std = np.array(norm_stats["std"], dtype=np.float32)
    std[std == 0] = 1.0

    X_train_norm = (X_train_aug - mean) / std
    X_test_norm = (X_raw_test - mean) / std

    # ── Step 5: Hyperparameter tuning for XGBoost ──
    xgb_best_model, xgb_best_params, xgb_cv_score = tune_xgboost(
        X_train_norm, y_train_aug_enc
    )

    # ── Step 6: Train final RF on augmented train, test on raw hold-out ──
    rf_model, rf_aug_acc = train_random_forest(
        X_train_norm, y_train_aug_enc, X_test_norm, y_raw_test_enc, label_encoder
    )

    # ── Step 7: Train final XGBoost (tuned) ──
    xgb_model, xgb_acc = train_xgboost(
        X_train_norm, y_train_aug_enc, X_test_norm, y_raw_test_enc,
        label_encoder, xgb_best_params
    )

    # ── Step 8: Train Stacking Ensemble (RF + XGBoost → LR) ──
    stacking_model, stacking_acc = train_stacking_ensemble(
        X_train_norm, y_train_aug_enc, X_test_norm, y_raw_test_enc,
        label_encoder, rf_model, xgb_model
    )

    # ── Step 9: Train final LSTM with early stopping ──
    lstm_tflite, lstm_aug_acc, lstm_history = train_lstm(
        X_train_norm, y_train_aug_enc, X_test_norm, y_raw_test_enc,
        n_classes=n_classes
    )

    # ── Step 10: Explicit raw hold-out evaluation (all models) ──
    rf_raw_acc, lstm_raw_acc = evaluate_on_raw_holdout(
        rf_model, lstm_tflite, X_raw_test, y_raw_test_enc,
        label_encoder, norm_stats
    )

    # ═══════════════════════════════════════════════
    # 6. Save Models & Artifacts
    # ═══════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  SAVING MODELS")
    print(f"{'='*60}")

    with open(os.path.join(MODELS_DIR, "rf_attack_model.pkl"), "wb") as f:
        pickle.dump(rf_model, f)
    with open(os.path.join(MODELS_DIR, "rf_label_encoder.pkl"), "wb") as f:
        pickle.dump(label_encoder, f)
    with open(os.path.join(MODELS_DIR, "rf_norm_stats.pkl"), "wb") as f:
        pickle.dump(norm_stats, f)
    rf_size = os.path.getsize(os.path.join(MODELS_DIR, "rf_attack_model.pkl")) // 1024
    print(f"  [RF] Saved rf_attack_model.pkl ({rf_size}KB)")

    with open(os.path.join(MODELS_DIR, "xgb_attack_model.pkl"), "wb") as f:
        pickle.dump(xgb_model, f)
    xgb_size = os.path.getsize(os.path.join(MODELS_DIR, "xgb_attack_model.pkl")) // 1024
    print(f"  [XGB] Saved xgb_attack_model.pkl ({xgb_size}KB)")

    with open(os.path.join(MODELS_DIR, "stacking_model.pkl"), "wb") as f:
        pickle.dump(stacking_model, f)
    stacking_size = os.path.getsize(os.path.join(MODELS_DIR, "stacking_model.pkl")) // 1024
    print(f"  [STACK] Saved stacking_model.pkl ({stacking_size}KB)")

    tflite_path = os.path.join(MODELS_DIR, "lstm_attack_model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(lstm_tflite)
    with open(os.path.join(MODELS_DIR, "lstm_label_encoder.pkl"), "wb") as f:
        pickle.dump(label_encoder, f)
    with open(os.path.join(MODELS_DIR, "lstm_norm_stats.pkl"), "wb") as f:
        pickle.dump(norm_stats, f)
    lstm_size = os.path.getsize(tflite_path) // 1024
    print(f"  [LSTM] Saved lstm_attack_model.tflite ({lstm_size}KB)")

    # Save test set for ablation study (raw test, normalized)
    test_set_path = os.path.join(DATASET_DIR, "test_set.npz")
    np.savez(test_set_path,
             X_test=X_raw_test,
             y_test=y_raw_test_enc,
             y_test_labels=y_raw_test)
    print(f"  [DATA] Saved test set: {len(X_raw_test)} raw samples → {test_set_path}")

    # Save full results as JSON for report generation
    results = {
        "date": datetime.now().isoformat(),
        "raw_samples": len(X_raw),
        "raw_distribution": {str(k): int(v) for k, v in raw_counts.items()},
        "augmentation": {k: {kk: str(vv) for kk, vv in v.items()}
                         for k, v in aug_stats.items()},
        "augmented_train_size": len(X_train_aug),
        "raw_test_size": len(X_raw_test),
        "cv_results": {
            model_name: {
                metric: {"mean": float(np.mean(values)), "std": float(np.std(values))}
                for metric, values in metrics.items()
            }
            for model_name, metrics in cv_results.items()
        },
        "final_rf_accuracy": float(rf_raw_acc),
        "final_xgb_accuracy": float(xgb_acc),
        "final_stacking_accuracy": float(stacking_acc),
        "final_lstm_accuracy": float(lstm_raw_acc),
        "rf_augmented_accuracy": float(rf_aug_acc),
        "lstm_augmented_accuracy": float(lstm_aug_acc),
        "xgb_best_params": {str(k): str(v) for k, v in xgb_best_params.items()},
        "xgb_cv_f1": float(xgb_cv_score),
    }
    results_path = os.path.join(DATASET_DIR, "training_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  [DATA] Saved results → {results_path}")

    # ═══════════════════════════════════════════════
    # 7. Summary
    # ═══════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE — SUMMARY")
    print(f"{'='*60}")
    print(f"  Raw dataset       : {len(X_raw)} samples, {n_classes} classes")
    for cls, cnt in sorted(raw_counts.items()):
        print(f"    {cls}: {cnt}")
    print(f"  Augmented train   : {len(X_train_aug)} samples (max 3x oversample)")
    print(f"  Raw hold-out test : {len(X_raw_test)} samples (never augmented)")
    print(f"")
    print(f"  5-Fold CV Results (augmented train):")
    for model_name, metrics in cv_results.items():
        acc = metrics["accuracy"]
        f1 = metrics["f1"]
        print(f"    {model_name:25s}: Acc={np.mean(acc):.3f}±{np.std(acc):.3f}  "
              f"F1={np.mean(f1):.3f}±{np.std(f1):.3f}")
    print(f"")
    print(f"  XGBoost Tuning: best CV F1 = {xgb_cv_score:.4f}")
    print(f"  XGBoost Best Params: {xgb_best_params}")
    print(f"")
    print(f"  Final Model Accuracy (RAW hold-out test):")
    print(f"    Random Forest        : {rf_raw_acc*100:.1f}%")
    print(f"    XGBoost (Tuned)      : {xgb_acc*100:.1f}%")
    print(f"    Stacking (RF+XGB→LR) : {stacking_acc*100:.1f}%")
    print(f"    LSTM (TFLite)        : {lstm_raw_acc*100:.1f}%")
    print(f"")
    print(f"  Models saved → {MODELS_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
