#!/usr/bin/env python3
"""
Post-processing relabeler for IoT Honeypot dataset.

During live collection, GT entries may not exist yet when sessions are
processed (the GT entry is written AFTER the attack function completes,
but sessions close DURING the attack). This script retroactively fixes
labels by reading the complete GT log and matching timestamps.

Usage:
    python3 relabel_dataset.py
    python3 relabel_dataset.py --dataset path/to/csv --gt path/to/gt.jsonl
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta

DEFAULT_DATASET = "dataset/honeypot_dataset.csv"
DEFAULT_GT_LOG = "dataset/ground_truth.jsonl"


def load_gt_windows(gt_path):
    """Load all ground-truth time windows."""
    windows = []
    if not os.path.exists(gt_path):
        print(f"[ERROR] GT log not found: {gt_path}")
        return windows

    with open(gt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                start = datetime.fromisoformat(entry["start_ts"])
                end = datetime.fromisoformat(entry["end_ts"])
                label = entry["label"]
                windows.append((start, end, label))
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"[WARN] Skipping GT entry: {e}")
                continue

    return windows


def resolve_label(timestamp, windows, tolerance_sec=3):
    """Find the GT label for a given timestamp."""
    tolerance = timedelta(seconds=tolerance_sec)
    for start, end, label in windows:
        if (start - tolerance) <= timestamp <= (end + tolerance):
            return label
    return "benign"


def relabel(dataset_path, gt_path):
    """Relabel the dataset using the complete GT log."""
    windows = load_gt_windows(gt_path)
    if not windows:
        print("[ERROR] No GT windows loaded. Aborting.")
        return

    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found: {dataset_path}")
        return

    # Read all rows
    with open(dataset_path) as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not rows:
        print("[WARN] Dataset is empty.")
        return

    # Count original labels
    original_counts = {}
    for row in rows:
        lbl = row["label"]
        original_counts[lbl] = original_counts.get(lbl, 0) + 1

    # Relabel
    changes = 0
    for row in rows:
        try:
            ts = datetime.fromisoformat(row["timestamp"])
        except ValueError:
            continue
        new_label = resolve_label(ts, windows)
        if new_label != row["label"]:
            changes += 1
        row["label"] = new_label

    # Count new labels
    new_counts = {}
    for row in rows:
        lbl = row["label"]
        new_counts[lbl] = new_counts.get(lbl, 0) + 1

    # Write back
    with open(dataset_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n  [RELABEL] Processed {len(rows)} rows, {changes} labels changed")
    print(f"  Before: {original_counts}")
    print(f"  After:  {new_counts}")
    print(f"  GT windows: {len(windows)}")

    return new_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Relabel dataset from GT log")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--gt", default=DEFAULT_GT_LOG)
    args = parser.parse_args()
    relabel(args.dataset, args.gt)
