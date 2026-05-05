"""
Cowrie Honeypot Log Parser
Parses Cowrie JSON logs to extract attack-related features
for the ML classification pipeline.

Cowrie log location (Docker):
  /home/cpu1029/cowrie/var/log/cowrie/cowrie.json*
  /home/cpu1029/cowrie-docker/cowrie/var/log/cowrie.json*
"""

import json
import glob
import os
from datetime import datetime, timedelta
from collections import defaultdict


# Cowrie log search paths (Docker volume mounts on this Pi)
COWRIE_LOG_PATHS = [
    "/home/cpu1029/iot-honeypot-ml/logs/cowrie_all.json",
    "/home/cpu1029/iot-honeypot-ml/cowrie_logs/cowrie.json*",
    "/home/cpu1029/cowrie/var/log/cowrie/cowrie.json*",
    "/home/cpu1029/cowrie-docker/cowrie/var/log/cowrie.json*",
    "/home/cpu1029/cowrie-docker/cowrie/var/log/cowrie/cowrie.json*",
]

# Event IDs from Cowrie
EVENT_LOGIN_ATTEMPT = "cowrie.login.success"
EVENT_LOGIN_FAILED = "cowrie.login.failed"
EVENT_COMMAND_INPUT = "cowrie.command.input"
EVENT_SESSION_CONNECT = "cowrie.session.connect"
EVENT_SESSION_CLOSED = "cowrie.session.closed"


def find_cowrie_logs() -> list:
    """Find all available Cowrie JSON log files."""
    logs = []
    for pattern in COWRIE_LOG_PATHS:
        logs.extend(glob.glob(pattern))
    return sorted(logs)


def parse_log_file(filepath: str) -> list:
    """
    Parse a single Cowrie JSON log file.
    Each line is a separate JSON object.
    """
    events = []
    try:
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                    events.append(event)
                except json.JSONDecodeError:
                    continue
    except (IOError, PermissionError) as e:
        print(f"[cowrie_parser] Warning: Cannot read {filepath}: {e}")
    return events


def extract_features(events: list, window_seconds: int = 60) -> dict:
    """
    Extract attack features from Cowrie events within a time window.

    Parameters
    ----------
    events : list of dict
        Cowrie JSON events.
    window_seconds : int
        Only consider events from the last N seconds.

    Returns
    -------
    dict with feature keys matching feature_engineering.FEATURE_COLUMNS
    """
    now = datetime.utcnow()
    cutoff = now - timedelta(seconds=window_seconds)

    usernames = set()
    passwords = set()
    src_ips = set()
    src_ports = []
    dst_ports = []
    login_attempts = 0
    failed_logins = 0
    commands_executed = 0
    session_starts = {}
    session_durations = []

    for event in events:
        # Parse timestamp
        ts_str = event.get("timestamp", "")
        try:
            ts = datetime.strptime(ts_str[:19], "%Y-%m-%dT%H:%M:%S")
        except (ValueError, IndexError):
            continue

        if ts < cutoff:
            continue

        event_id = event.get("eventid", "")
        session = event.get("session", "")

        # Track source IPs and ports
        src_ip = event.get("src_ip", "")
        if src_ip:
            src_ips.add(src_ip)

        src_port = event.get("src_port")
        if src_port:
            src_ports.append(int(src_port))

        dst_port = event.get("dst_port")
        if dst_port:
            dst_ports.append(int(dst_port))

        # Login attempts
        if event_id in (EVENT_LOGIN_ATTEMPT, EVENT_LOGIN_FAILED):
            login_attempts += 1
            username = event.get("username", "")
            password = event.get("password", "")
            if username:
                usernames.add(username)
            if password:
                passwords.add(password)

        if event_id == EVENT_LOGIN_FAILED:
            failed_logins += 1

        # Commands
        if event_id == EVENT_COMMAND_INPUT:
            commands_executed += 1

        # Session tracking
        if event_id == EVENT_SESSION_CONNECT:
            session_starts[session] = ts
        elif event_id == EVENT_SESSION_CLOSED and session in session_starts:
            duration = (ts - session_starts[session]).total_seconds()
            session_durations.append(duration)
            del session_starts[session]

    # Compute aggregated features
    avg_session = (
        sum(session_durations) / len(session_durations) if session_durations else 0.0
    )
    avg_src_port = sum(src_ports) / len(src_ports) if src_ports else 0.0
    most_common_dst = max(set(dst_ports), key=dst_ports.count) if dst_ports else 2222

    return {
        "login_attempts": login_attempts,
        "failed_logins": failed_logins,
        "unique_usernames": len(usernames),
        "unique_passwords": len(passwords),
        "commands_executed": commands_executed,
        "session_duration_sec": round(avg_session, 2),
        "unique_src_ips": len(src_ips),
        "src_port_mean": round(avg_src_port, 2),
        "dst_port": most_common_dst,
    }


def get_latest_features(window_seconds: int = 60) -> dict:
    """
    High-level API: find logs, parse, extract features.
    Called by inference_pi.py each inference cycle.

    Parameters
    ----------
    window_seconds : int
        Time window in seconds to look back.

    Returns
    -------
    dict of Cowrie-derived features
    """
    log_files = find_cowrie_logs()

    if not log_files:
        print("[cowrie_parser] No Cowrie log files found — returning zeros")
        return {
            "login_attempts": 0,
            "failed_logins": 0,
            "unique_usernames": 0,
            "unique_passwords": 0,
            "commands_executed": 0,
            "session_duration_sec": 0.0,
            "unique_src_ips": 0,
            "src_port_mean": 0.0,
            "dst_port": 2222,
        }

    # Parse the most recent log file (last in sorted list)
    latest_log = log_files[-1]
    events = parse_log_file(latest_log)
    print(f"[cowrie_parser] Parsed {len(events)} events from {latest_log}")

    return extract_features(events, window_seconds)


if __name__ == "__main__":
    features = get_latest_features(window_seconds=300)
    print("\n[cowrie_parser] Extracted features:")
    for k, v in features.items():
        print(f"  {k}: {v}")
