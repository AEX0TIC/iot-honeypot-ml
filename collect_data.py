#!/usr/bin/env python3
"""
IoT Honeypot — Data Collection v3 (Ground-Truth Join)
======================================================
Reads sensors continuously while monitoring the Cowrie log.
Instead of deriving labels from Cowrie features (tautological),
labels come from the attack simulator's ground-truth JSONL log
by matching Cowrie session timestamps to attack time windows.

Supports --fake-hour to simulate different times of day so that
hour_of_day and is_night have diversity across collection runs.

Labeling logic:
  1. Load ground-truth time windows from dataset/ground_truth.jsonl
  2. For each completed Cowrie session, find which GT window its
     timestamp falls into → that's the label
  3. Sessions outside any GT window → "benign" (background noise)
  4. Idle sensor-only rows during GT attack windows get the attack label
  5. Idle sensor-only rows outside GT windows → "benign"

Output: dataset/honeypot_dataset.csv
"""

import os
import sys
import json
import csv
import time
import signal
import argparse
import glob
from datetime import datetime, timedelta
from collections import defaultdict

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from deployment.sensor_reader import get_sensor_features

# ─── Paths ────────────────────────────────────
COWRIE_LOG_PATHS = [
    "/home/cpu1029/iot-honeypot-ml/cowrie_logs/cowrie_live.json",
    "/home/cpu1029/iot-honeypot-ml/cowrie_logs/cowrie.json",
    "/home/cpu1029/iot-honeypot-ml/logs/cowrie_all.json",
    "/home/cpu1029/iot-honeypot-ml/logs/cowrie.json",
    "/var/lib/docker/volumes/eebbab8a3564f920f0ee4f482d4acbee7d3f989c3c6cfc58c0c561dbd5a2730c/_data/log/cowrie/cowrie.json",
]

COWRIE_DOCKER_LOG = "/var/lib/docker/volumes/eebbab8a3564f920f0ee4f482d4acbee7d3f989c3c6cfc58c0c561dbd5a2730c/_data/log/cowrie/cowrie.json"
COWRIE_LOCAL_COPY = "/home/cpu1029/iot-honeypot-ml/cowrie_logs/cowrie_live.json"

OUTPUT_DIR = os.path.join(PROJECT_DIR, "dataset")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "honeypot_dataset.csv")
GROUND_TRUTH_LOG = os.path.join(OUTPUT_DIR, "ground_truth.jsonl")

CSV_COLUMNS = [
    "timestamp",
    "login_attempts", "failed_logins", "unique_usernames",
    "unique_passwords", "commands_executed", "session_duration_sec",
    "unique_src_ips", "src_port_mean", "dst_port",
    "temperature_C", "voltage_V", "current_mA", "power_mW",
    "hour_of_day", "is_night",
    "label",
]


# ═══════════════════════════════════════════════
# Ground-Truth Label Resolver
# ═══════════════════════════════════════════════

class GroundTruthResolver:
    """
    Loads ground-truth time windows from the simulator's JSONL log
    and resolves labels by timestamp matching.
    """

    def __init__(self, gt_path=GROUND_TRUTH_LOG):
        self.windows = []  # [(start, end, label), ...]
        self.gt_path = gt_path
        self._last_size = 0
        self._reload()

    def _reload(self):
        """Reload GT log if it has grown (simulator is appending live)."""
        if not os.path.exists(self.gt_path):
            return
        try:
            current_size = os.path.getsize(self.gt_path)
            if current_size == self._last_size:
                return
            self._last_size = current_size

            self.windows.clear()
            with open(self.gt_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        start = datetime.fromisoformat(entry["start_ts"])
                        end = datetime.fromisoformat(entry["end_ts"])
                        label = entry["label"]
                        self.windows.append((start, end, label))
                    except (json.JSONDecodeError, KeyError, ValueError):
                        continue
        except Exception as e:
            print(f"[GT] Reload error: {e}")

    def resolve(self, timestamp):
        """
        Given a datetime, find which ground-truth window it falls into.
        Returns the label, or "benign" if no window matches.

        Uses a tolerance of ±3 seconds to handle slight timing mismatches
        between the simulator clock and the collection clock.
        """
        self._reload()  # Check for new entries

        tolerance = timedelta(seconds=3)
        for start, end, label in self.windows:
            if (start - tolerance) <= timestamp <= (end + tolerance):
                return label

        return "benign"

    def get_active_label(self, timestamp):
        """
        For sensor-only rows: what attack (if any) is happening right now?
        Returns the label of the currently-active GT window, or "benign".
        """
        self._reload()
        for start, end, label in self.windows:
            if start <= timestamp <= end:
                return label
        return "benign"


# ═══════════════════════════════════════════════
# Cowrie Log Tailer
# ═══════════════════════════════════════════════

class CowrieLogTailer:
    """Tail Cowrie JSON log and extract per-session features."""

    def __init__(self):
        self._sync_cowrie_log()
        self.log_path = self._find_log()
        self.last_pos = 0
        self.sessions = defaultdict(list)
        self.completed_sessions = []
        self._sync_counter = 0

        if self.log_path:
            try:
                self.last_pos = os.path.getsize(self.log_path)
            except OSError:
                self.last_pos = 0
            print(f"[COWRIE] Tailing: {self.log_path}")
            print(f"[COWRIE] Starting from byte {self.last_pos}")
        else:
            print("[COWRIE] WARNING: No Cowrie log found!")

    def _sync_cowrie_log(self):
        try:
            import subprocess
            os.makedirs(os.path.dirname(COWRIE_LOCAL_COPY), exist_ok=True)
            result = subprocess.run(
                ["sudo", "cp", COWRIE_DOCKER_LOG, COWRIE_LOCAL_COPY],
                capture_output=True, timeout=5
            )
            if result.returncode == 0:
                subprocess.run(
                    ["sudo", "chown", f"{os.getuid()}:{os.getgid()}", COWRIE_LOCAL_COPY],
                    capture_output=True, timeout=5
                )
        except Exception:
            pass

    def _find_log(self):
        for path in COWRIE_LOG_PATHS:
            for match in glob.glob(path):
                if os.path.isfile(match):
                    return match
        return None

    def poll(self):
        self._sync_counter += 1
        if self._sync_counter % 5 == 0:
            self._sync_cowrie_log()

        if not self.log_path or not os.path.exists(self.log_path):
            return

        try:
            current_size = os.path.getsize(self.log_path)
            if current_size < self.last_pos:
                self.last_pos = 0
            if current_size == self.last_pos:
                return

            with open(self.log_path, "r") as f:
                f.seek(self.last_pos)
                new_data = f.read()
                self.last_pos = f.tell()

            for line in new_data.strip().splitlines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    session_id = event.get("session", "unknown")
                    self.sessions[session_id].append(event)
                    if event.get("eventid") == "cowrie.session.closed":
                        self._process_session(session_id)
                except json.JSONDecodeError:
                    continue
        except Exception as e:
            print(f"[COWRIE] Read error: {e}")

    def _process_session(self, session_id):
        """Extract features from a completed session. NO label derivation here."""
        events = self.sessions.pop(session_id, [])
        if not events:
            return

        eids = [e.get("eventid", "") for e in events]

        failed_logins = sum(1 for x in eids if "login.failed" in x)
        success_logins = sum(1 for x in eids if "login.success" in x)
        login_attempts = failed_logins + success_logins
        commands = sum(1 for x in eids if "command" in x)

        usernames = set()
        passwords = set()
        src_ips = set()
        src_ports = []
        dst_port = 2222
        duration = 0.0
        session_timestamp = None

        for e in events:
            if "username" in e:
                usernames.add(e["username"])
            if "password" in e:
                passwords.add(e["password"])
            if "src_ip" in e:
                src_ips.add(e["src_ip"])
            if "src_port" in e:
                src_ports.append(e["src_port"])
            if "dst_port" in e:
                dst_port = e["dst_port"]
            if "duration" in e:
                duration = float(e["duration"])
            # Get the session's actual timestamp from the first event
            if session_timestamp is None:
                ts_str = e.get("timestamp", "")
                if ts_str:
                    try:
                        # Cowrie logs UTC; convert to local time to match GT
                        session_timestamp = datetime.fromisoformat(
                            ts_str.replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
                    except ValueError:
                        pass

        if session_timestamp is None:
            session_timestamp = datetime.now()

        features = {
            "login_attempts": login_attempts,
            "failed_logins": failed_logins,
            "unique_usernames": len(usernames),
            "unique_passwords": len(passwords),
            "commands_executed": commands,
            "session_duration_sec": round(duration, 2),
            "unique_src_ips": len(src_ips),
            "src_port_mean": round(float(sum(src_ports) / len(src_ports)), 2) if src_ports else 0.0,
            "dst_port": dst_port,
        }

        # No label here — that comes from ground truth
        self.completed_sessions.append((features, session_timestamp))
        print(f"  [SESSION] {session_id[:12]} | logins={login_attempts} "
              f"cmds={commands} dur={duration:.1f}s @ {session_timestamp.strftime('%H:%M:%S')}")

    def drain_completed(self):
        sessions = list(self.completed_sessions)
        self.completed_sessions.clear()
        return sessions


# ═══════════════════════════════════════════════
# Main Collection Loop
# ═══════════════════════════════════════════════

def collect_data(duration_sec=300, interval_sec=1.0, fake_hour=None):
    """
    Main collection loop with ground-truth label joining.

    Parameters
    ----------
    duration_sec : int
        How long to collect. 0 = until Ctrl+C.
    interval_sec : float
        Sensor sampling interval.
    fake_hour : int or None
        If set (0-23), override hour_of_day and is_night with this hour.
        This allows simulating different times of day across runs.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    write_header = not os.path.exists(OUTPUT_FILE)
    tailer = CowrieLogTailer()
    gt_resolver = GroundTruthResolver()
    rows_written = 0
    start_time = time.time()

    # Graceful shutdown
    running = True
    def signal_handler(sig, frame):
        nonlocal running
        print("\n[COLLECT] Stopping (Ctrl+C)...")
        running = False
    signal.signal(signal.SIGINT, signal_handler)

    # Determine hour settings
    if fake_hour is not None:
        display_hour = fake_hour
        display_night = 1 if (fake_hour >= 22 or fake_hour < 6) else 0
        hour_info = f"fake={fake_hour}:00 (is_night={display_night})"
    else:
        display_hour = None
        hour_info = "real system time"

    print(f"\n{'='*60}")
    print(f"  IoT Honeypot — Data Collection v3 (Ground-Truth)")
    print(f"  Duration  : {'unlimited' if duration_sec == 0 else f'{duration_sec}s'}")
    print(f"  Interval  : {interval_sec}s")
    print(f"  Hour mode : {hour_info}")
    print(f"  GT log    : {GROUND_TRUTH_LOG}")
    print(f"  Output    : {OUTPUT_FILE}")
    print(f"{'='*60}\n")

    last_idle_write = 0

    with open(OUTPUT_FILE, "a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            csvfile.flush()

        while running:
            elapsed = time.time() - start_time
            if duration_sec > 0 and elapsed >= duration_sec:
                break

            # 1. Poll Cowrie
            tailer.poll()

            # 2. Read sensors
            sensor_data = get_sensor_features(simulate=False)

            # 3. Time features
            now = datetime.now()
            if fake_hour is not None:
                hour = fake_hour
                is_night = 1 if (fake_hour >= 22 or fake_hour < 6) else 0
            else:
                hour = now.hour
                is_night = 1 if (hour >= 22 or hour < 6) else 0
            timestamp = now.isoformat()

            # 4. Write rows for completed sessions with GT labels
            completed = tailer.drain_completed()
            for cowrie_feats, session_ts in completed:
                # Look up label from ground truth by session timestamp
                label = gt_resolver.resolve(session_ts)

                row = {
                    "timestamp": session_ts.isoformat(),
                    **cowrie_feats,
                    "temperature_C": sensor_data["temperature_C"],
                    "voltage_V": sensor_data["voltage_V"],
                    "current_mA": sensor_data["current_mA"],
                    "power_mW": sensor_data["power_mW"],
                    "hour_of_day": hour,
                    "is_night": is_night,
                    "label": label,
                }
                writer.writerow(row)
                rows_written += 1

            # 5. Periodic sensor-only rows (every 10s)
            #    Label comes from GT: if an attack is active now, label it.
            current_elapsed = int(elapsed)
            if current_elapsed >= last_idle_write + 10:
                last_idle_write = current_elapsed
                # What's happening right now according to GT?
                active_label = gt_resolver.get_active_label(now)

                row = {
                    "timestamp": timestamp,
                    "login_attempts": 0,
                    "failed_logins": 0,
                    "unique_usernames": 0,
                    "unique_passwords": 0,
                    "commands_executed": 0,
                    "session_duration_sec": 0.0,
                    "unique_src_ips": 0,
                    "src_port_mean": 0.0,
                    "dst_port": 2222,
                    "temperature_C": sensor_data["temperature_C"],
                    "voltage_V": sensor_data["voltage_V"],
                    "current_mA": sensor_data["current_mA"],
                    "power_mW": sensor_data["power_mW"],
                    "hour_of_day": hour,
                    "is_night": is_night,
                    "label": active_label,
                }
                writer.writerow(row)
                rows_written += 1

            csvfile.flush()

            # Status every 30 seconds
            if current_elapsed > 0 and current_elapsed % 30 == 0 and elapsed - start_time > 1:
                remaining = f"{duration_sec - elapsed:.0f}s left" if duration_sec > 0 else "running"
                gt_entries = len(gt_resolver.windows)
                print(f"  [{remaining}] Rows={rows_written} | "
                      f"Temp={sensor_data['temperature_C']}°C | "
                      f"GT entries={gt_entries} | "
                      f"Active sessions={len(tailer.sessions)}")

            time.sleep(interval_sec)

    print(f"\n{'='*60}")
    print(f"  Collection Complete!")
    print(f"  Total rows   : {rows_written}")
    print(f"  Duration     : {time.time() - start_time:.1f}s")
    print(f"  Output       : {OUTPUT_FILE}")
    print(f"{'='*60}")
    return rows_written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IoT Honeypot Data Collection v3")
    parser.add_argument("--duration", type=int, default=300,
                        help="Collection duration in seconds (0=unlimited)")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Sensor sampling interval in seconds")
    parser.add_argument("--fake-hour", type=int, default=None, choices=range(24),
                        metavar="[0-23]",
                        help="Override hour_of_day (simulate different times)")
    args = parser.parse_args()
    collect_data(duration_sec=args.duration, interval_sec=args.interval,
                 fake_hour=args.fake_hour)
