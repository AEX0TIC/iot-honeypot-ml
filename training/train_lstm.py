"""
train_lstm.py
-------------
Train an LSTM model to capture temporal/sequential attack patterns
in IoT honeypot telemetry data.

Outputs:
    ../models/lstm_attack_model.h5          – Keras model
    ../models/lstm_attack_model.tflite      – TFLite for Raspberry Pi
    ../models/lstm_label_encoder.pkl        – label encoder
    ../models/lstm_norm_stats.pkl           – normalisation stats
    ../models/lstm_metrics.json             – evaluation metrics

Run:
    cd training
    python train_lstm.py
"""

import os
import sys
import json
import joblib
import numpy as np
from datetime import datetime

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preprocess import prepare_dataset

# ── Paths ─────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

H5_PATH       = os.path.join(MODEL_DIR, "lstm_attack_model.h5")
TFLITE_PATH   = os.path.join(MODEL_DIR, "lstm_attack_model.tflite")
ENCODER_PATH  = os.path.join(MODEL_DIR, "lstm_label_encoder.pkl")
NORM_PATH     = os.path.join(MODEL_DIR, "lstm_norm_stats.pkl")
METRICS_PATH  = os.path.join(MODEL_DIR, "lstm_metrics.json")

# ── Hyperparameters ───────────────────────────────────────────────────
LSTM_UNITS  = 64
DENSE_UNITS = 32
EPOCHS      = 30
BATCH_SIZE  = 32
DROPOUT     = 0.3
LEARNING_RATE = 0.001


def reshape_for_lstm(X):
    """Reshape (samples, features) → (samples, 1, features) for LSTM."""
    return X.reshape((X.shape[0], 1, X.shape[1]))


def build_model(n_features: int, n_classes: int):
    """Build a compact LSTM model suitable for TFLite conversion."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        LSTM(LSTM_UNITS, input_shape=(1, n_features), return_sequences=False),
        Dropout(DROPOUT),
        Dense(DENSE_UNITS, activation="relu"),
        Dropout(DROPOUT),
        Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def convert_to_tflite(model, save_path: str):
    """Convert Keras model → TFLite for Raspberry Pi deployment."""
    import tensorflow as tf
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # Enable Select TF ops for LSTM compatibility
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False
    tflite_model = converter.convert()
    with open(save_path, "wb") as f:
        f.write(tflite_model)
    size_kb = os.path.getsize(save_path) / 1024
    print(f"       TFLite model size: {size_kb:.1f} KB")


def train():
    print("=" * 60)
    print("  LSTM Training — IoT Honeypot Sequential Attack Detector")
    print("=" * 60)

    # 1. Data
    print("\n[1/5] Loading and preprocessing data …")
    X_train, X_test, y_train, y_test, le, norm_stats = prepare_dataset()
    n_classes = len(le.classes_)
    n_features = X_train.shape[1]
    print(f"       Train: {X_train.shape}  |  Test: {X_test.shape}")
    print(f"       Classes ({n_classes}): {list(le.classes_)}")

    # Reshape for LSTM
    X_train_lstm = reshape_for_lstm(X_train)
    X_test_lstm  = reshape_for_lstm(X_test)
    print(f"       LSTM input shape: {X_train_lstm.shape}")

    # 2. Build
    print(f"\n[2/5] Building LSTM model …")
    model = build_model(n_features, n_classes)
    model.summary()

    # 3. Train
    print(f"\n[3/5] Training for {EPOCHS} epochs …")
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    ]

    history = model.fit(
        X_train_lstm, y_train,
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    # 4. Evaluate
    print("\n[4/5] Evaluating on test set …")
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    y_pred_prob = model.predict(X_test_lstm)
    y_pred = np.argmax(y_pred_prob, axis=1)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=le.classes_,
                                   output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"       Accuracy: {acc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=le.classes_)}")
    print("Confusion Matrix:")
    print(cm)

    # 5. Save
    print("\n[5/5] Saving artefacts …")
    model.save(H5_PATH)
    print(f"       ✓ Keras  → {H5_PATH}")

    convert_to_tflite(model, TFLITE_PATH)
    print(f"       ✓ TFLite → {TFLITE_PATH}")

    joblib.dump(le, ENCODER_PATH)
    joblib.dump(norm_stats, NORM_PATH)

    metrics = {
        "model": "LSTM",
        "accuracy": round(acc, 4),
        "epochs_trained": len(history.history["loss"]),
        "lstm_units": LSTM_UNITS,
        "dense_units": DENSE_UNITS,
        "dropout": DROPOUT,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "timestamp": datetime.now().isoformat(),
        "classification_report": report,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"       ✓ Encoder→ {ENCODER_PATH}")
    print(f"       ✓ Stats  → {NORM_PATH}")
    print(f"       ✓ Metrics→ {METRICS_PATH}")
    print("\n✅ LSTM training pipeline complete.\n")


if __name__ == "__main__":
    train()
