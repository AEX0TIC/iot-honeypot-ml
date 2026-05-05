"""
Feature Engineering Module for IoT Honeypot ML
Extracts and transforms features from Cowrie honeypot logs and sensor data
for attack classification using RF and LSTM models.
"""

import numpy as np
from datetime import datetime


# ─────────────────────────────────────────────
# Feature column order (must match training)
# ─────────────────────────────────────────────
FEATURE_COLUMNS = [
    "login_attempts",
    "failed_logins",
    "unique_usernames",
    "unique_passwords",
    "commands_executed",
    "session_duration_sec",
    "unique_src_ips",
    "src_port_mean",
    "dst_port",
    "temperature_C",
    "voltage_V",
    "current_mA",
    "power_mW",
    "hour_of_day",
    "is_night",
]

NUM_FEATURES = len(FEATURE_COLUMNS)


def build_feature_vector(cowrie_features: dict, sensor_features: dict) -> np.ndarray:
    """
    Combine Cowrie log features and sensor readings into a single
    feature vector aligned with the training column order.

    Parameters
    ----------
    cowrie_features : dict
        Keys matching Cowrie-derived feature names.
    sensor_features : dict
        Keys: temperature_C, voltage_V, current_mA, power_mW

    Returns
    -------
    np.ndarray  shape (1, NUM_FEATURES)
    """
    now = datetime.now()
    hour = now.hour
    is_night = 1 if (hour >= 22 or hour < 6) else 0

    vector = np.zeros((1, NUM_FEATURES), dtype=np.float32)

    # Cowrie features
    vector[0, 0] = cowrie_features.get("login_attempts", 0)
    vector[0, 1] = cowrie_features.get("failed_logins", 0)
    vector[0, 2] = cowrie_features.get("unique_usernames", 0)
    vector[0, 3] = cowrie_features.get("unique_passwords", 0)
    vector[0, 4] = cowrie_features.get("commands_executed", 0)
    vector[0, 5] = cowrie_features.get("session_duration_sec", 0.0)
    vector[0, 6] = cowrie_features.get("unique_src_ips", 0)
    vector[0, 7] = cowrie_features.get("src_port_mean", 0.0)
    vector[0, 8] = cowrie_features.get("dst_port", 2222)

    # Sensor features
    vector[0, 9] = sensor_features.get("temperature_C", 0.0)
    vector[0, 10] = sensor_features.get("voltage_V", 0.0)
    vector[0, 11] = sensor_features.get("current_mA", 0.0)
    vector[0, 12] = sensor_features.get("power_mW", 0.0)

    # Temporal features
    vector[0, 13] = hour
    vector[0, 14] = is_night

    return vector


def normalize_features(vector: np.ndarray, norm_stats: dict) -> np.ndarray:
    """
    Apply z-score normalization using saved training statistics.

    Parameters
    ----------
    vector : np.ndarray  shape (1, NUM_FEATURES)
    norm_stats : dict with keys 'mean' and 'std' (np.ndarray each)

    Returns
    -------
    np.ndarray  shape (1, NUM_FEATURES), normalized
    """
    mean = np.array(norm_stats["mean"], dtype=np.float32)
    std = np.array(norm_stats["std"], dtype=np.float32)

    # Avoid division by zero
    std[std == 0] = 1.0

    return (vector - mean) / std


def reshape_for_lstm(vector: np.ndarray, time_steps: int = 1) -> np.ndarray:
    """
    Reshape a 2D feature vector into 3D for LSTM input.

    Parameters
    ----------
    vector : np.ndarray  shape (1, NUM_FEATURES)
    time_steps : int, default 1

    Returns
    -------
    np.ndarray  shape (1, time_steps, NUM_FEATURES)
    """
    return vector.reshape(1, time_steps, NUM_FEATURES)


def get_simulated_cowrie_features() -> dict:
    """Return realistic simulated Cowrie features for testing."""
    return {
        "login_attempts": np.random.randint(5, 50),
        "failed_logins": np.random.randint(3, 40),
        "unique_usernames": np.random.randint(1, 10),
        "unique_passwords": np.random.randint(1, 15),
        "commands_executed": np.random.randint(0, 20),
        "session_duration_sec": np.random.uniform(1.0, 300.0),
        "unique_src_ips": np.random.randint(1, 5),
        "src_port_mean": np.random.uniform(30000, 65000),
        "dst_port": np.random.choice([2222, 2223]),
    }


def get_simulated_sensor_features() -> dict:
    """Return realistic simulated sensor features for testing."""
    return {
        "temperature_C": np.random.uniform(20.0, 55.0),
        "voltage_V": np.random.uniform(0.8, 1.0),
        "current_mA": np.random.uniform(-1.0, 5.0),
        "power_mW": np.random.uniform(0.0, 10.0),
    }
