"""
Ablation Study for IoT Honeypot ML
===================================
Compares detection performance across 3 input configurations:
  Case 1: Only Cowrie features (sensor features zeroed)
  Case 2: Only Sensor features (Cowrie features zeroed)
  Case 3: Cowrie + Sensor (full 15-feature vector)

Methodology:
  - Uses the held-out test set (20% stratified split) from training
  - Feature masking: zeros out the irrelevant feature group per case
  - Measures Accuracy, per-class Precision/Recall, FPR, and Latency

Metrics: Accuracy, False Positive Rate, Detection Latency
"""

import os
import sys
import time
import json
import pickle
import numpy as np
from datetime import datetime
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")

from utils.feature_engineering import (
    normalize_features,
    reshape_for_lstm,
    NUM_FEATURES,
    FEATURE_COLUMNS,
)

# Feature group indices (matching FEATURE_COLUMNS order)
# Indices 0-8:  Cowrie features (login_attempts...dst_port)
# Indices 9-12: Sensor features (temperature_C, voltage_V, current_mA, power_mW)
# Indices 13-14: Temporal features (hour_of_day, is_night) — always present
COWRIE_INDICES = list(range(0, 9))     # 9 Cowrie features
SENSOR_INDICES = list(range(9, 13))    # 4 sensor features
TEMPORAL_INDICES = list(range(13, 15)) # 2 temporal features (always kept)


# ═══════════════════════════════════════════════
# Load Models
# ═══════════════════════════════════════════════

def load_models():
    with open(os.path.join(MODELS_DIR, "rf_attack_model.pkl"), "rb") as f:
        rf_model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "rf_label_encoder.pkl"), "rb") as f:
        rf_encoder = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "rf_norm_stats.pkl"), "rb") as f:
        rf_norm = pickle.load(f)

    with open(os.path.join(MODELS_DIR, "lstm_label_encoder.pkl"), "rb") as f:
        lstm_encoder = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "lstm_norm_stats.pkl"), "rb") as f:
        lstm_norm = pickle.load(f)

    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            import tflite_runtime.interpreter as tfl
            Interpreter = tfl.Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter

    lstm_interp = Interpreter(
        model_path=os.path.join(MODELS_DIR, "lstm_attack_model.tflite")
    )
    lstm_interp.allocate_tensors()

    return rf_model, rf_encoder, rf_norm, lstm_interp, lstm_encoder, lstm_norm


# ═══════════════════════════════════════════════
# Prediction Functions
# ═══════════════════════════════════════════════

def predict_rf(model, encoder, norm_stats, vector):
    normalized = normalize_features(vector, norm_stats)
    pred = model.predict(normalized)
    proba = model.predict_proba(normalized)
    label = encoder.inverse_transform(pred)[0]
    conf = float(np.max(proba))
    return label, conf


def predict_lstm(interpreter, encoder, norm_stats, vector):
    normalized = normalize_features(vector, norm_stats)
    lstm_in = reshape_for_lstm(normalized)
    inp_det = interpreter.get_input_details()
    out_det = interpreter.get_output_details()
    interpreter.set_tensor(inp_det[0]["index"], lstm_in.astype(np.float32))
    interpreter.invoke()
    output = interpreter.get_tensor(out_det[0]["index"])
    pred_cls = int(np.argmax(output, axis=1)[0])
    conf = float(np.max(output))
    label = encoder.inverse_transform([pred_cls])[0]
    return label, conf


# ═══════════════════════════════════════════════
# Load Test Data
# ═══════════════════════════════════════════════

def load_test_data():
    """Load the held-out test set saved by the training pipeline."""
    test_path = os.path.join(DATASET_DIR, "test_set.npz")
    if os.path.exists(test_path):
        data = np.load(test_path, allow_pickle=True)
        X_test = data["X_test"]
        y_test_enc = data["y_test"]
        y_test_labels = data["y_test_labels"]
        print(f"  Loaded test set: {len(X_test)} samples from {test_path}")
        return X_test, y_test_enc, y_test_labels
    else:
        print(f"  [WARNING] Test set not found at {test_path}")
        print(f"  Run train_models.py first to generate the test set.")
        sys.exit(1)


def apply_feature_mask(X, mask_indices):
    """Zero out specified feature indices to simulate ablation."""
    X_masked = X.copy()
    for idx in mask_indices:
        X_masked[:, idx] = 0.0
    return X_masked


# ═══════════════════════════════════════════════
# Run Ablation
# ═══════════════════════════════════════════════

def run_ablation():
    print("=" * 65)
    print("  ABLATION STUDY — IoT Honeypot ML")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)
    print()

    rf_model, rf_enc, rf_norm, lstm_interp, lstm_enc, lstm_norm = load_models()
    X_test, y_test_enc, y_test_labels = load_test_data()

    n_samples = len(X_test)
    classes = list(rf_enc.classes_)
    print(f"  Classes: {classes}")
    print(f"  Test distribution: {dict(Counter(y_test_labels))}")

    # Define the 3 ablation cases by which features to ZERO OUT
    cases = {
        "Case 1: Cowrie Only":    SENSOR_INDICES,   # zero sensor → keep Cowrie + temporal
        "Case 2: Sensor Only":    COWRIE_INDICES,    # zero Cowrie → keep sensor + temporal
        "Case 3: Cowrie + Sensor": [],               # zero nothing → full features
    }

    results = {}

    for case_name, zero_indices in cases.items():
        print(f"\n{'─' * 65}")
        print(f"  {case_name}")
        if zero_indices:
            zeroed_names = [FEATURE_COLUMNS[i] for i in zero_indices]
            print(f"  (zeroed: {', '.join(zeroed_names)})")
        else:
            print(f"  (all features active)")
        print(f"{'─' * 65}")

        # Apply feature mask
        X_masked = apply_feature_mask(X_test, zero_indices)

        rf_correct = 0
        lstm_correct = 0
        rf_fp = 0
        lstm_fp = 0
        benign_total = 0
        rf_latencies = []
        lstm_latencies = []
        rf_preds = []
        lstm_preds = []

        for i in range(n_samples):
            vector = X_masked[i:i+1].astype(np.float32)
            expected = y_test_labels[i]

            if expected == "benign":
                benign_total += 1

            # RF prediction + timing
            t0 = time.perf_counter()
            rf_label, rf_conf = predict_rf(rf_model, rf_enc, rf_norm, vector)
            rf_latencies.append((time.perf_counter() - t0) * 1000)
            rf_preds.append(rf_label)
            if rf_label == expected:
                rf_correct += 1
            elif expected == "benign":
                rf_fp += 1

            # LSTM prediction + timing
            t0 = time.perf_counter()
            lstm_label, lstm_conf = predict_lstm(lstm_interp, lstm_enc, lstm_norm, vector)
            lstm_latencies.append((time.perf_counter() - t0) * 1000)
            lstm_preds.append(lstm_label)
            if lstm_label == expected:
                lstm_correct += 1
            elif expected == "benign":
                lstm_fp += 1

        rf_acc = rf_correct / n_samples * 100
        lstm_acc = lstm_correct / n_samples * 100
        rf_fpr = rf_fp / max(benign_total, 1) * 100
        lstm_fpr = lstm_fp / max(benign_total, 1) * 100
        rf_lat = np.mean(rf_latencies)
        lstm_lat = np.mean(lstm_latencies)

        print(f"\n  {'Metric':<35s} {'RF':>10s} {'LSTM':>10s}")
        print(f"  {'─'*55}")
        print(f"  {'Accuracy (%)':<35s} {rf_acc:>10.2f} {lstm_acc:>10.2f}")
        print(f"  {'False Positive Rate (%)':<35s} {rf_fpr:>10.2f} {lstm_fpr:>10.2f}")
        print(f"  {'Avg Latency (ms)':<35s} {rf_lat:>10.2f} {lstm_lat:>10.2f}")
        print(f"  {'Correct / Total':<35s} {rf_correct:>5d}/{n_samples:<4d} {lstm_correct:>5d}/{n_samples:<4d}")

        # Per-class accuracy
        print(f"\n  Per-class accuracy:")
        for cls in classes:
            cls_mask = y_test_labels == cls
            cls_n = cls_mask.sum()
            if cls_n == 0:
                continue
            rf_cls_correct = sum(1 for j in range(n_samples) if cls_mask[j] and rf_preds[j] == cls)
            lstm_cls_correct = sum(1 for j in range(n_samples) if cls_mask[j] and lstm_preds[j] == cls)
            print(f"    {cls:<25s} RF: {rf_cls_correct}/{cls_n} ({rf_cls_correct/cls_n*100:.0f}%)  "
                  f"LSTM: {lstm_cls_correct}/{cls_n} ({lstm_cls_correct/cls_n*100:.0f}%)")

        print(f"\n  RF prediction distribution:  {dict(Counter(rf_preds))}")
        print(f"  LSTM prediction distribution: {dict(Counter(lstm_preds))}")

        results[case_name] = {
            "rf_accuracy": round(rf_acc, 2),
            "lstm_accuracy": round(lstm_acc, 2),
            "rf_false_positive_rate": round(rf_fpr, 2),
            "lstm_false_positive_rate": round(lstm_fpr, 2),
            "rf_avg_latency_ms": round(rf_lat, 3),
            "lstm_avg_latency_ms": round(lstm_lat, 3),
            "rf_predictions": dict(Counter(rf_preds)),
            "lstm_predictions": dict(Counter(lstm_preds)),
            "n_samples": n_samples,
        }

    # ═══════════════════════════════════════════
    # Summary Table
    # ═══════════════════════════════════════════
    print(f"\n\n{'=' * 65}")
    print("  ABLATION STUDY — SUMMARY")
    print(f"{'=' * 65}")
    print(f"\n  {'Case':<28s} {'RF Acc%':>8s} {'LSTM Acc%':>10s} {'RF FPR%':>8s} {'LSTM FPR%':>10s} {'RF ms':>7s} {'LSTM ms':>8s}")
    print(f"  {'─'*80}")
    for case_name, r in results.items():
        short = case_name.split(": ")[1]
        print(f"  {short:<28s} {r['rf_accuracy']:>8.2f} {r['lstm_accuracy']:>10.2f} "
              f"{r['rf_false_positive_rate']:>8.2f} {r['lstm_false_positive_rate']:>10.2f} "
              f"{r['rf_avg_latency_ms']:>7.3f} {r['lstm_avg_latency_ms']:>8.3f}")

    # Save results
    os.makedirs(LOGS_DIR, exist_ok=True)
    output_file = os.path.join(LOGS_DIR, "ablation_study_results.json")
    results["metadata"] = {
        "timestamp": datetime.now().isoformat(),
        "total_samples": n_samples,
        "test_distribution": {k: int(v) for k, v in Counter(y_test_labels).items()},
        "attack_types": classes,
        "feature_groups": {
            "cowrie": [FEATURE_COLUMNS[i] for i in COWRIE_INDICES],
            "sensor": [FEATURE_COLUMNS[i] for i in SENSOR_INDICES],
            "temporal": [FEATURE_COLUMNS[i] for i in TEMPORAL_INDICES],
        },
        "methodology": "Feature masking on held-out 20% stratified test set",
    }
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to: {output_file}")

    # Also save to dataset/
    dataset_file = os.path.join(DATASET_DIR, "ablation_results.json")
    with open(dataset_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to: {dataset_file}")

    print(f"\n{'=' * 65}")
    print("  ABLATION STUDY COMPLETE")
    print(f"{'=' * 65}")

    return results


if __name__ == "__main__":
    run_ablation()
