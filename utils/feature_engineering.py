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


# ─────────────────────────────────────────────
# Model feature set (training v3 and live inference)
#
# This is the single source of truth: train_models.py and
# deployment/inference_pi.py both import it, so the features the
# models are trained on are exactly the features they see live.
# ─────────────────────────────────────────────

# Base features from the CSV (dst_port dropped: always 2222, zero importance)
BASE_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c != "dst_port"]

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

MODEL_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + DERIVED_FEATURES

# Longest lookback window: live inference must keep at least this much history
MAX_WINDOW_SEC = 60


def compute_derived_features(df):
    """
    Add DERIVED_FEATURES to a DataFrame of collected rows.

    `df` needs a "timestamp" column plus BASE_FEATURE_COLUMNS, one row per
    completed Cowrie session or periodic sensor-only reading (the format
    collect_data.py writes). Rows are sorted by timestamp; the window
    features for each row sum the session rows in the preceding
    15/30/60 seconds, including the row itself.

    Features:
      - Per-row ratios: fail_ratio, cmds_per_sec, login_cmd_ratio, etc.
      - Binary indicators: has_session, has_commands, long_session
      - Interaction: dur_x_cmds, session_intensity
      - Multi-scale temporal windows (15s, 30s, 60s lookback):
        sessions, logins, failed, commands, duration, fail_ratio, cmd_rate
    """
    import pandas as pd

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


def make_row(timestamp: datetime, cowrie_features: dict, sensor_features: dict,
             hour: int = None) -> dict:
    """
    Build one row in the collect_data.py CSV format (without the label).

    Pass empty `cowrie_features` for a sensor-only row. `hour` overrides
    the hour of day (defaults to the timestamp's hour).
    """
    hour = timestamp.hour if hour is None else hour
    row = {
        "timestamp": timestamp.isoformat(),
        "login_attempts": cowrie_features.get("login_attempts", 0),
        "failed_logins": cowrie_features.get("failed_logins", 0),
        "unique_usernames": cowrie_features.get("unique_usernames", 0),
        "unique_passwords": cowrie_features.get("unique_passwords", 0),
        "commands_executed": cowrie_features.get("commands_executed", 0),
        "session_duration_sec": cowrie_features.get("session_duration_sec", 0.0),
        "unique_src_ips": cowrie_features.get("unique_src_ips", 0),
        "src_port_mean": cowrie_features.get("src_port_mean", 0.0),
        "dst_port": cowrie_features.get("dst_port", 2222),
        "temperature_C": sensor_features.get("temperature_C", 0.0),
        "voltage_V": sensor_features.get("voltage_V", 0.0),
        "current_mA": sensor_features.get("current_mA", 0.0),
        "power_mW": sensor_features.get("power_mW", 0.0),
        "hour_of_day": hour,
        "is_night": 1 if (hour >= 22 or hour < 6) else 0,
    }
    return row


class RowHistory:
    """
    Rolling buffer of recent rows for live inference.

    Keeps rows from the last `keep_seconds` so the 15/30/60 s window
    features can be computed exactly as in training.
    """

    def __init__(self, keep_seconds: int = MAX_WINDOW_SEC + 5):
        self.keep_seconds = keep_seconds
        self.rows = []

    def add(self, row: dict):
        self.rows.append(row)

    def _prune(self, oldest_needed: datetime):
        # Keep every row that can fall in the lookback window of the
        # oldest row we are about to score.
        cutoff = oldest_needed.timestamp() - self.keep_seconds
        self.rows = [r for r in self.rows
                     if datetime.fromisoformat(r["timestamp"]).timestamp() >= cutoff]

    def feature_matrix(self, new_rows: list, feature_columns: list) -> np.ndarray:
        """
        Add `new_rows`, then return their model features (one row each,
        in `feature_columns` order), computed over the whole history.
        """
        import pandas as pd

        if not new_rows:
            return np.zeros((0, len(feature_columns)), dtype=np.float32)
        for r in new_rows:
            self.add(r)
        self._prune(min(datetime.fromisoformat(r["timestamp"]) for r in new_rows))

        df = pd.DataFrame(self.rows)
        df["_row_id"] = range(len(df))
        df = compute_derived_features(df)
        wanted = {id(r) for r in new_rows}
        ids = [i for i, r in enumerate(self.rows) if id(r) in wanted]
        out = df.set_index("_row_id").loc[ids, feature_columns]
        return out.values.astype(np.float32)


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
    vector : np.ndarray  shape (1, n_features)
    time_steps : int, default 1

    Returns
    -------
    np.ndarray  shape (1, time_steps, n_features)
    """
    return vector.reshape(1, time_steps, vector.shape[-1])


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
