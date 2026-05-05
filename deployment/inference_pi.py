"""
IoT Honeypot ML — Inference Engine for Raspberry Pi 5

Runtime loop:
  1. Cowrie captures SSH/Telnet attacks → cowrie_parser extracts features
  2. DS18B20 + INA219 sensors report temp & power → sensor_reader
  3. Feature vector built → feature_engineering
  4. RF + LSTM classify attack type
  5. Alerts logged to logs/

Usage:
  python3 inference_pi.py              # live mode (real sensors + Cowrie)
  python3 inference_pi.py --simulate   # test mode (simulated data)
"""

import os
import sys
import time
import json
import argparse
import pickle
from datetime import datetime

import numpy as np

# ─── Resolve project paths ───────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")

# ─── Imports from project ────────────────────
from utils.feature_engineering import (
    build_feature_vector,
    normalize_features,
    reshape_for_lstm,
    get_simulated_cowrie_features,
    get_simulated_sensor_features,
    NUM_FEATURES,
)
from deployment.cowrie_parser import get_latest_features as get_cowrie_features
from deployment.sensor_reader import get_sensor_features


# ═══════════════════════════════════════════════
# Model Loaders
# ═══════════════════════════════════════════════

def load_rf_model():
    """Load Random Forest model, label encoder, and normalization stats."""
    model_path = os.path.join(MODELS_DIR, "rf_attack_model.pkl")
    encoder_path = os.path.join(MODELS_DIR, "rf_label_encoder.pkl")
    stats_path = os.path.join(MODELS_DIR, "rf_norm_stats.pkl")

    for p in [model_path, encoder_path, stats_path]:
        if not os.path.exists(p):
            print(f"[ERROR] Missing RF file: {p}")
            sys.exit(1)

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(encoder_path, "rb") as f:
        encoder = pickle.load(f)
    with open(stats_path, "rb") as f:
        norm_stats = pickle.load(f)

    print("[RF] Model loaded successfully")
    return model, encoder, norm_stats


def load_lstm_model():
    """Load TFLite LSTM model, label encoder, and normalization stats."""
    model_path = os.path.join(MODELS_DIR, "lstm_attack_model.tflite")
    encoder_path = os.path.join(MODELS_DIR, "lstm_label_encoder.pkl")
    stats_path = os.path.join(MODELS_DIR, "lstm_norm_stats.pkl")

    for p in [model_path, encoder_path, stats_path]:
        if not os.path.exists(p):
            print(f"[ERROR] Missing LSTM file: {p}")
            sys.exit(1)

    try:
        from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter
    except ImportError:
        try:
            import tflite_runtime.interpreter as tflite_mod
            TFLiteInterpreter = tflite_mod.Interpreter
        except ImportError:
            try:
                import tensorflow as tf
                TFLiteInterpreter = tf.lite.Interpreter
            except ImportError:
                print("[ERROR] No TFLite runtime found")
                print("  Install with: pip3 install ai-edge-litert")
                sys.exit(1)

    interpreter = TFLiteInterpreter(model_path=model_path)
    interpreter.allocate_tensors()

    with open(encoder_path, "rb") as f:
        encoder = pickle.load(f)
    with open(stats_path, "rb") as f:
        norm_stats = pickle.load(f)

    print("[LSTM] TFLite model loaded successfully")
    return interpreter, encoder, norm_stats


# ═══════════════════════════════════════════════
# Inference Functions
# ═══════════════════════════════════════════════

def predict_rf(model, encoder, norm_stats, features_vector):
    """Run Random Forest prediction."""
    normalized = normalize_features(features_vector, norm_stats)
    prediction = model.predict(normalized)
    probabilities = model.predict_proba(normalized)
    label = encoder.inverse_transform(prediction)[0]
    confidence = float(np.max(probabilities))
    return label, confidence


def predict_lstm(interpreter, encoder, norm_stats, features_vector):
    """Run LSTM TFLite prediction."""
    normalized = normalize_features(features_vector, norm_stats)
    lstm_input = reshape_for_lstm(normalized)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], lstm_input.astype(np.float32))
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])
    predicted_class = int(np.argmax(output, axis=1)[0])
    confidence = float(np.max(output))
    label = encoder.inverse_transform([predicted_class])[0]
    return label, confidence


# ═══════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════

class _NumpyEncoder(json.JSONEncoder):
    """Handle numpy types in JSON serialization."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def log_result(result: dict):
    """Append inference result to JSON log file."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    log_file = os.path.join(LOGS_DIR, f"inference_{date_str}.jsonl")

    with open(log_file, "a") as f:
        f.write(json.dumps(result, cls=_NumpyEncoder) + "\n")


def print_result(result: dict):
    """Pretty-print inference result to console."""
    print("\n" + "=" * 55)
    print(f"  Timestamp : {result['timestamp']}")
    print(f"  RF Label  : {result['rf_label']}  (conf: {result['rf_confidence']:.2%})")
    print(f"  LSTM Label: {result['lstm_label']}  (conf: {result['lstm_confidence']:.2%})")
    print(f"  Sensor    : temp={result['sensor']['temperature_C']}C  "
          f"V={result['sensor']['voltage_V']}  "
          f"mA={result['sensor']['current_mA']}  "
          f"mW={result['sensor']['power_mW']}")
    print(f"  Cowrie    : logins={result['cowrie']['login_attempts']}  "
          f"failed={result['cowrie']['failed_logins']}  "
          f"cmds={result['cowrie']['commands_executed']}  "
          f"IPs={result['cowrie']['unique_src_ips']}")
    print("=" * 55)


# ═══════════════════════════════════════════════
# Main Inference Loop
# ═══════════════════════════════════════════════

def run_inference_loop(simulate: bool = False, interval: int = 10, max_cycles: int = 0):
    """
    Main runtime loop.

    Parameters
    ----------
    simulate : bool
        Use simulated data instead of real sensors/Cowrie.
    interval : int
        Seconds between inference cycles.
    max_cycles : int
        Stop after N cycles (0 = run forever).
    """
    print("\n" + "=" * 55)
    print("  IoT Honeypot ML — Inference Engine")
    print(f"  Mode     : {'SIMULATE' if simulate else 'LIVE'}")
    print(f"  Interval : {interval}s")
    print(f"  Models   : {MODELS_DIR}")
    print(f"  Logs     : {LOGS_DIR}")
    print("=" * 55 + "\n")

    # Load models
    rf_model, rf_encoder, rf_norm = load_rf_model()
    lstm_interp, lstm_encoder, lstm_norm = load_lstm_model()

    cycle = 0
    try:
        while True:
            cycle += 1
            if max_cycles > 0 and cycle > max_cycles:
                print(f"\n[Done] Completed {max_cycles} cycles.")
                break

            print(f"\n--- Cycle {cycle} ---")

            # 1) Gather features
            if simulate:
                cowrie_feats = get_simulated_cowrie_features()
                sensor_feats = get_simulated_sensor_features()
            else:
                cowrie_feats = get_cowrie_features(window_seconds=interval)
                sensor_feats = get_sensor_features(simulate=False)

            # 2) Build feature vector
            vector = build_feature_vector(cowrie_feats, sensor_feats)

            # 3) Run predictions
            rf_label, rf_conf = predict_rf(rf_model, rf_encoder, rf_norm, vector)
            lstm_label, lstm_conf = predict_lstm(lstm_interp, lstm_encoder, lstm_norm, vector)

            # 4) Build result
            result = {
                "timestamp": datetime.now().isoformat(),
                "cycle": cycle,
                "rf_label": rf_label,
                "rf_confidence": round(rf_conf, 4),
                "lstm_label": lstm_label,
                "lstm_confidence": round(lstm_conf, 4),
                "cowrie": cowrie_feats,
                "sensor": sensor_feats,
            }

            # 5) Log and display
            log_result(result)
            print_result(result)

            # 6) Wait
            if max_cycles == 0 or cycle < max_cycles:
                time.sleep(interval)

    except KeyboardInterrupt:
        print(f"\n[Stopped] {cycle} cycles completed. Logs in {LOGS_DIR}")


# ═══════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="IoT Honeypot ML — Inference on Raspberry Pi"
    )
    parser.add_argument(
        "--simulate", action="store_true",
        help="Use simulated sensor/Cowrie data for testing"
    )
    parser.add_argument(
        "--interval", type=int, default=10,
        help="Seconds between inference cycles (default: 10)"
    )
    parser.add_argument(
        "--cycles", type=int, default=0,
        help="Number of inference cycles (0 = infinite, default: 0)"
    )
    args = parser.parse_args()

    run_inference_loop(
        simulate=args.simulate,
        interval=args.interval,
        max_cycles=args.cycles,
    )


if __name__ == "__main__":
    main()
