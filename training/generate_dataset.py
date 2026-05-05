"""
generate_dataset.py
-------------------
Generate a realistic synthetic CSV dataset that mimics Cowrie SSH honeypot
logs merged with IoT sensor telemetry for training the attack-detection
models.

Produces: ../data/realistic_hybrid_cowrie_iot_2000.csv

Attack classes:
  0  benign
  1  brute_force
  2  command_injection
  3  reconnaissance
  4  malware_download

Run:
    cd training
    python generate_dataset.py
"""

import os
import random
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_SAMPLES    = 2000
OUTPUT_PATH  = os.path.join(os.path.dirname(__file__), "..", "data",
                            "realistic_hybrid_cowrie_iot_2000.csv")

ATTACK_MAP = {
    "benign":            0,
    "brute_force":       1,
    "command_injection": 2,
    "reconnaissance":    3,
    "malware_download":  4,
}

# Class distribution (realistic: mostly benign)
CLASS_WEIGHTS = {
    "benign":            0.40,
    "brute_force":       0.20,
    "command_injection": 0.15,
    "reconnaissance":    0.15,
    "malware_download":  0.10,
}


def generate_sample(label: str) -> dict:
    """Generate one realistic sample conditioned on attack type."""

    if label == "benign":
        return {
            "temperature":        round(np.random.normal(30, 3), 1),
            "current_mA":         round(np.random.normal(320, 40), 1),
            "failed_logins":      np.random.choice([0, 1], p=[0.8, 0.2]),
            "successful_logins":  np.random.choice([0, 1, 2], p=[0.3, 0.5, 0.2]),
            "command_count":      np.random.randint(0, 5),
            "unique_commands":    np.random.randint(0, 4),
            "session_duration_sec": round(np.random.exponential(30), 1),
            "bytes_sent":         np.random.randint(0, 500),
            "bytes_received":     np.random.randint(0, 800),
            "login_attempt_rate": round(np.random.uniform(0, 0.3), 4),
            "source_port":        np.random.randint(1024, 65535),
            "dest_port":          np.random.choice([22, 23, 80]),
            "protocol_type":      np.random.choice([0, 1, 2], p=[0.6, 0.2, 0.2]),
            "hour_of_day":        np.random.randint(8, 22),
            "is_weekend":         np.random.choice([0, 1], p=[0.7, 0.3]),
        }

    elif label == "brute_force":
        return {
            "temperature":        round(np.random.normal(38, 4), 1),
            "current_mA":         round(np.random.normal(480, 50), 1),
            "failed_logins":      np.random.randint(10, 100),
            "successful_logins":  np.random.choice([0, 1], p=[0.7, 0.3]),
            "command_count":      np.random.randint(0, 3),
            "unique_commands":    np.random.randint(0, 2),
            "session_duration_sec": round(np.random.exponential(10), 1),
            "bytes_sent":         np.random.randint(100, 2000),
            "bytes_received":     np.random.randint(50, 500),
            "login_attempt_rate": round(np.random.uniform(1.5, 10.0), 4),
            "source_port":        np.random.randint(1024, 65535),
            "dest_port":          22,
            "protocol_type":      0,  # SSH
            "hour_of_day":        np.random.randint(0, 24),
            "is_weekend":         np.random.choice([0, 1], p=[0.5, 0.5]),
        }

    elif label == "command_injection":
        return {
            "temperature":        round(np.random.normal(35, 3), 1),
            "current_mA":         round(np.random.normal(420, 45), 1),
            "failed_logins":      np.random.randint(1, 8),
            "successful_logins":  1,
            "command_count":      np.random.randint(10, 50),
            "unique_commands":    np.random.randint(5, 25),
            "session_duration_sec": round(np.random.uniform(20, 300), 1),
            "bytes_sent":         np.random.randint(500, 5000),
            "bytes_received":     np.random.randint(200, 3000),
            "login_attempt_rate": round(np.random.uniform(0.2, 1.5), 4),
            "source_port":        np.random.randint(1024, 65535),
            "dest_port":          np.random.choice([22, 23]),
            "protocol_type":      np.random.choice([0, 1]),
            "hour_of_day":        np.random.randint(0, 24),
            "is_weekend":         np.random.choice([0, 1]),
        }

    elif label == "reconnaissance":
        return {
            "temperature":        round(np.random.normal(31, 3), 1),
            "current_mA":         round(np.random.normal(350, 35), 1),
            "failed_logins":      np.random.randint(2, 15),
            "successful_logins":  np.random.choice([0, 1], p=[0.6, 0.4]),
            "command_count":      np.random.randint(3, 20),
            "unique_commands":    np.random.randint(3, 15),
            "session_duration_sec": round(np.random.uniform(5, 60), 1),
            "bytes_sent":         np.random.randint(200, 2000),
            "bytes_received":     np.random.randint(100, 1500),
            "login_attempt_rate": round(np.random.uniform(0.5, 3.0), 4),
            "source_port":        np.random.randint(1024, 65535),
            "dest_port":          np.random.choice([22, 23, 80, 2222]),
            "protocol_type":      np.random.choice([0, 1, 2]),
            "hour_of_day":        np.random.randint(0, 24),
            "is_weekend":         np.random.choice([0, 1]),
        }

    elif label == "malware_download":
        return {
            "temperature":        round(np.random.normal(40, 5), 1),
            "current_mA":         round(np.random.normal(520, 60), 1),
            "failed_logins":      np.random.randint(1, 5),
            "successful_logins":  1,
            "command_count":      np.random.randint(5, 15),
            "unique_commands":    np.random.randint(3, 8),
            "session_duration_sec": round(np.random.uniform(30, 200), 1),
            "bytes_sent":         np.random.randint(100, 1000),
            "bytes_received":     np.random.randint(5000, 50000),
            "login_attempt_rate": round(np.random.uniform(0.1, 1.0), 4),
            "source_port":        np.random.randint(1024, 65535),
            "dest_port":          np.random.choice([22, 80]),
            "protocol_type":      np.random.choice([0, 2]),
            "hour_of_day":        np.random.choice([1, 2, 3, 4, 5, 23]),
            "is_weekend":         np.random.choice([0, 1], p=[0.4, 0.6]),
        }


def main():
    rows = []
    for label, weight in CLASS_WEIGHTS.items():
        n = int(N_SAMPLES * weight)
        for _ in range(n):
            sample = generate_sample(label)
            sample["attack_label"] = label
            rows.append(sample)

    # Pad to exactly N_SAMPLES
    while len(rows) < N_SAMPLES:
        label = random.choice(list(CLASS_WEIGHTS.keys()))
        sample = generate_sample(label)
        sample["attack_label"] = label
        rows.append(sample)

    random.shuffle(rows)
    df = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"✅ Dataset generated: {OUTPUT_PATH}")
    print(f"   Samples: {len(df)}")
    print(f"   Class distribution:\n{df['attack_label'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
