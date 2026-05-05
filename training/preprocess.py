"""
preprocess.py
-------------
Data loading, cleaning, encoding, and train/test splitting.
Used by both train_rf.py and train_lstm.py.

Run from the training/ directory:
    python preprocess.py          (standalone test)
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.feature_engineering import FEATURE_NAMES, normalize_features

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data",
                         "realistic_hybrid_cowrie_iot_2000.csv")


def load_and_clean(path: str = DATA_PATH) -> pd.DataFrame:
    """Load CSV and handle missing / invalid values."""
    df = pd.read_csv(path)

    # Drop fully-empty rows
    df.dropna(how="all", inplace=True)

    # Fill remaining NaNs with 0
    df.fillna(0, inplace=True)

    # Ensure numeric columns are correct dtype
    for col in FEATURE_NAMES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def encode_labels(df: pd.DataFrame, label_col: str = "attack_label"):
    """Encode string labels to integers; return array + encoder."""
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str))
    return y, le


def prepare_dataset(path: str = DATA_PATH, test_size: float = 0.2,
                    random_state: int = 42):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test, label_encoder, norm_stats
    """
    df = load_and_clean(path)

    # Features & labels
    feature_cols = [c for c in FEATURE_NAMES if c in df.columns]
    X = df[feature_cols].values.astype(np.float32)
    y, le = encode_labels(df)

    # Normalise
    X_norm, stats = normalize_features(X, fit=True)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=test_size, random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, le, stats


# ── Quick standalone test ────────────────────────────────────────────
if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, le, stats = prepare_dataset()
    print(f"✓ Training samples : {len(X_tr)}")
    print(f"✓ Test samples     : {len(X_te)}")
    print(f"✓ Features         : {X_tr.shape[1]}")
    print(f"✓ Classes          : {list(le.classes_)}")
