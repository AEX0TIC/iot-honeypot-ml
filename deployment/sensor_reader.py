"""
Sensor Reader for Raspberry Pi 5
Reads DS18B20 temperature sensor and INA219 power monitor.

Hardware:
  - DS18B20 on 1-Wire bus (/sys/bus/w1/devices/28-*)
    Two sensors detected: 28-02e1e380ea57, 28-82e1e380ea57
  - INA219 on I2C (board.SCL, board.SDA)

Returns sensor dict compatible with feature_engineering.build_feature_vector()
"""

import glob
import time
import os

# ─────────────────────────────────────────────
# DS18B20 Temperature Sensor
# ─────────────────────────────────────────────
W1_BASE = "/sys/bus/w1/devices/"


def _find_all_ds18b20() -> list:
    """Locate all DS18B20 device files. Returns list of paths."""
    devices = sorted(glob.glob(W1_BASE + "28-*"))
    return [d + "/w1_slave" for d in devices]


def _find_ds18b20() -> str:
    """Locate first DS18B20 device file. Returns path or empty string."""
    devices = _find_all_ds18b20()
    return devices[0] if devices else ""


def read_temperature(device_path: str = None) -> float:
    """
    Read temperature from DS18B20.
    
    Parameters
    ----------
    device_path : str, optional
        Specific w1_slave path. If None, uses first detected sensor.
    
    Returns temperature in Celsius, or None on failure.
    """
    temp_file = device_path or _find_ds18b20()
    if not temp_file:
        return None

    for attempt in range(3):  # Retry up to 3 times on CRC failure
        try:
            with open(temp_file, "r") as f:
                content = f.read()

            if not content:
                continue

            lines = content.strip().splitlines()
            if len(lines) < 2:
                continue

            if "YES" not in lines[0]:
                # CRC check failed, retry after brief wait
                time.sleep(0.1)
                continue

            if "t=" not in lines[1]:
                continue

            raw = float(lines[1].split("t=")[1])
            temp_c = raw / 1000.0

            # Sanity check: DS18B20 range is -55 to +125°C
            if -55.0 <= temp_c <= 125.0:
                return round(temp_c, 3)
            else:
                return None

        except Exception:
            time.sleep(0.1)
            continue

    return None


def read_all_temperatures() -> dict:
    """
    Read temperature from all connected DS18B20 sensors.
    
    Returns
    -------
    dict mapping device ID to temperature in Celsius.
    Example: {"28-02e1e380ea57": 23.187, "28-82e1e380ea57": 24.062}
    """
    results = {}
    for path in _find_all_ds18b20():
        # Extract device ID from path (e.g. 28-02e1e380ea57)
        dev_id = os.path.basename(os.path.dirname(path))
        temp = read_temperature(device_path=path)
        # Filter out ghost readings: DS18B20 returns t=0 when data pin is disconnected
        if temp is not None and temp != 0.0:
            results[dev_id] = temp
    return results


# ─────────────────────────────────────────────
# CPU Temperature Fallback (Raspberry Pi SoC)
# ─────────────────────────────────────────────
CPU_TEMP_PATH = "/sys/class/thermal/thermal_zone0/temp"


def read_cpu_temperature() -> float:
    """
    Read the Raspberry Pi SoC (CPU) temperature.
    This is always available and varies with workload —
    perfect fallback when DS18B20 is not wired correctly.
    
    Returns temperature in Celsius, or None on failure.
    """
    try:
        with open(CPU_TEMP_PATH, "r") as f:
            raw = f.read().strip()
        temp_c = float(raw) / 1000.0
        return round(temp_c, 3)
    except Exception:
        return None


# ─────────────────────────────────────────────
# INA219 Power Monitor
# ─────────────────────────────────────────────
_ina = None


def _get_ina219():
    """Lazy-init INA219 sensor (avoids import errors on non-Pi systems)."""
    global _ina
    if _ina is None:
        try:
            import board
            import busio
            from adafruit_ina219 import INA219

            i2c = busio.I2C(board.SCL, board.SDA)
            _ina = INA219(i2c)
        except Exception as e:
            print(f"[sensor_reader] INA219 init failed: {e}")
            _ina = "UNAVAILABLE"
    return _ina


def read_power() -> dict:
    """
    Read voltage, current, and power from INA219.
    Returns dict or None on failure.
    """
    ina = _get_ina219()
    if ina == "UNAVAILABLE" or ina is None:
        return None

    try:
        voltage = round(ina.bus_voltage, 4)
        current = round(ina.current, 4)
        # Compute power from V * I for better accuracy than ina.power
        power = round(abs(voltage * current), 4)
        return {
            "voltage_V": voltage,
            "current_mA": current,
            "power_mW": power,
        }
    except Exception as e:
        print(f"[sensor_reader] INA219 read error: {e}")
        return None


# ─────────────────────────────────────────────
# Combined Sensor Reading
# ─────────────────────────────────────────────
def get_sensor_features(simulate: bool = False) -> dict:
    """
    Read all sensors and return feature dict.

    Parameters
    ----------
    simulate : bool
        If True, return simulated values (for testing without hardware).

    Returns
    -------
    dict with keys: temperature_C, voltage_V, current_mA, power_mW
    """
    if simulate:
        import numpy as np

        return {
            "temperature_C": round(np.random.uniform(20.0, 55.0), 3),
            "voltage_V": round(np.random.uniform(0.8, 1.0), 4),
            "current_mA": round(np.random.uniform(-1.0, 5.0), 4),
            "power_mW": round(np.random.uniform(0.0, 10.0), 4),
        }

    # Real hardware reading — DS18B20 (with CPU temp fallback)
    all_temps = read_all_temperatures()
    if all_temps:
        # Use the average of all DS18B20 sensors
        temp = round(sum(all_temps.values()) / len(all_temps), 3)
    else:
        # Fallback: use Pi SoC (CPU) temperature — always available
        # and varies with workload (attacks → more CPU → higher temp)
        temp = read_cpu_temperature()

    # Real hardware reading — INA219
    power_data = read_power()

    features = {
        "temperature_C": temp if temp is not None else 0.0,
        "voltage_V": 0.0,
        "current_mA": 0.0,
        "power_mW": 0.0,
    }

    if power_data:
        features["voltage_V"] = power_data["voltage_V"]
        features["current_mA"] = power_data["current_mA"]
        features["power_mW"] = power_data["power_mW"]

    return features


if __name__ == "__main__":
    print("[sensor_reader] Reading sensors...\n")

    # Show all DS18B20 sensors
    all_temps = read_all_temperatures()
    if all_temps:
        print(f"  DS18B20 sensors found: {len(all_temps)}")
        for dev_id, temp in all_temps.items():
            print(f"    {dev_id}: {temp}°C")
    else:
        print("  DS18B20: NOT DETECTED or returning 0 (wiring issue)")
        # Try CPU temp
        cpu_temp = read_cpu_temperature()
        if cpu_temp is not None:
            print(f"  CPU temp fallback: {cpu_temp}°C ✓")
        else:
            print("  CPU temp fallback: FAILED")

    # Show INA219
    power_data = read_power()
    if power_data:
        print(f"\n  INA219:")
        print(f"    Voltage:  {power_data['voltage_V']} V")
        print(f"    Current:  {power_data['current_mA']} mA")
        print(f"    Power:    {power_data['power_mW']} mW")
    else:
        print("\n  INA219: NOT DETECTED (check I2C: sudo i2cdetect -y 1)")

    # Combined
    print(f"\n  Combined features:")
    data = get_sensor_features(simulate=False)
    for k, v in data.items():
        print(f"    {k}: {v}")
