# IoT Honeypot ML — Intelligent Attack Detection System

A machine-learning-based intrusion detection system for IoT networks that
combines **Cowrie SSH/Telnet honeypot** logs with **real-time sensor telemetry**
(DS18B20 temperature + INA219 current) to detect and classify cyber-attacks.

## Architecture

| Component | Environment | Purpose |
|-----------|-------------|---------|
| **Training pipeline** | Windows + VS Code | Preprocess data, train RF & LSTM models |
| **Deployment engine** | Raspberry Pi | Real-time inference using TFLite + sensor data |

## Attack Classes

| Label | Description |
|-------|-------------|
| `benign` | Normal/legitimate traffic |
| `brute_force` | Repeated login attempts |
| `command_injection` | Malicious shell commands post-login |
| `reconnaissance` | Port scanning, fingerprinting |
| `malware_download` | Downloading malicious payloads |

## Project Structure

```
iot-honeypot-ml/
├── data/
│   └── realistic_hybrid_cowrie_iot_2000.csv   ← training dataset
├── training/
│   ├── generate_dataset.py     ← synthetic data generator
│   ├── preprocess.py           ← cleaning, encoding, normalisation
│   ├── train_rf.py             ← Random Forest training
│   └── train_lstm.py           ← LSTM training + TFLite conversion
├── models/
│   ├── rf_attack_model.pkl     ← trained Random Forest
│   ├── lstm_attack_model.h5    ← trained LSTM (Keras)
│   └── lstm_attack_model.tflite← Pi-optimised LSTM
├── deployment/
│   ├── inference_pi.py         ← main real-time detection (Pi)
│   ├── sensor_reader.py        ← DS18B20 + INA219 readers
│   └── cowrie_parser.py        ← Cowrie log feature extraction
├── utils/
│   └── feature_engineering.py  ← shared feature definitions
├── logs/                       ← detection & alert logs (runtime)
├── notebooks/                  ← Jupyter experiments (optional)
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies (Windows)

```bash
pip install -r requirements.txt
```

### 2. Generate dataset

```bash
cd training
python generate_dataset.py
```

### 3. Train models

```bash
python train_rf.py
python train_lstm.py
```

### 4. Deploy to Raspberry Pi

Copy the following to the Pi:
- `deployment/` folder
- `models/` folder (`.pkl` + `.tflite`)
- `utils/` folder

```bash
# On Raspberry Pi
pip install joblib numpy scikit-learn tflite-runtime
python deployment/inference_pi.py
```

For Windows testing with simulated data:
```bash
python deployment/inference_pi.py --simulate
```

## Models

### Random Forest
- **Type:** Ensemble (200 trees)
- **Strength:** Fast, interpretable, strong baseline
- **Output:** `.pkl` (scikit-learn)

### LSTM (Long Short-Term Memory)
- **Type:** Deep learning / sequential
- **Strength:** Captures temporal attack patterns
- **Output:** `.h5` (Keras) → `.tflite` (Raspberry Pi)

## Hardware (Raspberry Pi Deployment)

| Sensor | Interface | Purpose |
|--------|-----------|---------|
| DS18B20 | 1-Wire GPIO | Temperature anomaly detection |
| INA219 | I2C | Current draw anomaly detection |
| Cowrie | Log files | SSH/Telnet honeypot events |

## Technologies

- Python 3.9+
- scikit-learn, TensorFlow/Keras, TFLite
- pandas, numpy, joblib
- Cowrie SSH honeypot
- Raspberry Pi OS

## Viva Explanation

> "We separate training and deployment. Model training and experimentation are
> done in VS Code on a high-resource system, while Raspberry Pi runs lightweight
> inference scripts to detect attacks in real time using Cowrie logs and sensor
> telemetry."

## License

Academic / Research use — University project.
