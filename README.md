<div align="center">

# IoT Honeypot ML

**Cross-layer intrusion detection for IoT: honeypot logs + hardware sensor telemetry, classified on the edge.**

<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0a0a0c?style=flat-square" alt="MIT license"></a>
<img src="https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
<img src="https://img.shields.io/badge/Raspberry%20Pi-5-A22846?style=flat-square&logo=raspberrypi&logoColor=white" alt="Raspberry Pi 5">
<img src="https://img.shields.io/badge/TensorFlow-Lite-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow Lite">
<img src="https://img.shields.io/badge/honeypot-Cowrie-555?style=flat-square" alt="Cowrie">
<a href="https://github.com/AEX0TIC/iot-honeypot-ml/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/AEX0TIC/iot-honeypot-ml/codeql.yml?style=flat-square&label=CodeQL" alt="CodeQL"></a>

</div>

A Raspberry Pi 5 runs a [Cowrie](https://github.com/cowrie/cowrie) SSH/Telnet honeypot while DS18B20 and INA219 sensors record the device's temperature and power draw. Each honeypot session is turned into network, behavioural and time-window features, joined with the sensor readings, and classified into five classes: **benign, brute force, command injection, malware download and port scan**.

Labels come from the attack simulator's **ground-truth time windows**, not from the features themselves, so the models can't learn a labelling rule by accident.

<table>
<tr>
<td align="center"><b>94.1%</b><br><sub>accuracy (XGBoost)</sub></td>
<td align="center"><b>0.944</b><br><sub>macro F1</sub></td>
<td align="center"><b>3.7%</b><br><sub>false-alarm rate</sub></td>
<td align="center"><b>2.7 ms</b><br><sub>per prediction</sub></td>
<td align="center"><b>4,240</b><br><sub>real samples</sub></td>
</tr>
</table>

<sub>Measured on a held-out set of 848 raw (non-augmented) samples collected on the Pi. Source: <a href="dataset/ablation_results.json"><code>dataset/ablation_results.json</code></a>.</sub>

## How it works

```mermaid
flowchart LR
    A[attack_simulator.py<br/>SSH attacks via paramiko] -->|attacks| B[Cowrie honeypot<br/>on Raspberry Pi 5]
    A -->|start/end timestamps| GT[(ground_truth.jsonl)]
    B -->|cowrie.json| C[collect_data.py]
    S[DS18B20 temperature<br/>INA219 voltage/current] --> C
    GT -->|labels by time window| C
    C --> D[(honeypot_dataset.csv)]
    D --> E[train_models.py<br/>RF · XGBoost · Stacking · LSTM]
    E --> F[models/<br/>.pkl + .tflite]
    F --> G[inference_pi.py<br/>live detection on the Pi]
```

1. **Attack.** `attack_simulator.py` runs real SSH attacks against the honeypot and logs the exact time window and label of each one.
2. **Collect.** `collect_data.py` tails Cowrie's JSON log, reads the sensors every second, and labels each row by the ground-truth window it falls in. Rows outside any window are benign.
3. **Engineer features.** 14 base features get 29 derived ones: ratios (fail ratio, commands per second), indicators (long session, has commands) and rolling **15 s, 30 s and 60 s windows**. The code lives in one place, [`utils/feature_engineering.py`](utils/feature_engineering.py), and training and live inference both use it.
4. **Train.** Stratified 80/20 split *before* augmentation, augmentation on the training set only (at most 3×), 5-fold cross-validation, and final scoring on the raw hold-out set.
5. **Detect.** On the Pi, `inference_pi.py` builds rows exactly as the collector does: one per finished Cowrie session, plus a sensor-only row each cycle. It keeps 60 s of history for the window features and classifies each session with the Random Forest and the TFLite LSTM.

## Results

### Model comparison

| Model | Accuracy | Macro F1 | Latency |
|---|---:|---:|---:|
| Logistic Regression | 81.7% | 0.830 | 0.06 ms |
| Decision Tree | 85.8% | 0.866 | 0.07 ms |
| Random Forest | 90.3% | 0.910 | 34.5 ms |
| Gradient Boosting | 93.8% | 0.940 | 1.3 ms |
| **XGBoost** | **94.1%** | **0.944** | **2.7 ms** |
| LSTM (TFLite) | 87.9% | 0.887 | 0.02 ms |

### Per-class (XGBoost)

| Class | Precision | Recall | F1 | Test samples |
|---|---:|---:|---:|---:|
| benign | 0.963 | 0.963 | 0.963 | 190 |
| brute_force | 0.898 | 0.943 | 0.920 | 158 |
| command_injection | 0.938 | 0.924 | 0.931 | 198 |
| malware_download | 0.929 | 0.909 | 0.918 | 186 |
| port_scan | 0.991 | 0.983 | 0.987 | 116 |

### What the ablation study shows

| Feature set | Features | XGBoost accuracy |
|---|---:|---:|
| Sensor + time only | 6 | 67.7% |
| Base features only | 14 | 76.1% |
| Base + ratios + 30 s window | 28 | 89.3% |
| Cowrie + time + derived (no sensors) | 38 | 93.6% |
| **Full: Cowrie + sensors + time + all windows** | **42** | **94.1%** |

- **Time windows matter most.** Adding the 15/30/60 s windows lifts accuracy from 75% to 94%.
- **Sensors alone are weak but useful.** On their own they reach 68%. With network features they add a further 0.5 points.
- **Confidence gating.** Acting only on predictions with at least 70% confidence keeps 92% of traffic at **97.4% accuracy**, and the 90% threshold reaches 98.6%.
- **Most important features:** unique source IPs, unique usernames, login attempts and the 30 s command window.

## Quick start

```bash
git clone https://github.com/AEX0TIC/iot-honeypot-ml.git
cd iot-honeypot-ml
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Try it without hardware.** Simulated sensors and Cowrie data (train the models first, see below):

```bash
python deployment/inference_pi.py --simulate --cycles 5
```

**Full pipeline on a Raspberry Pi** with Cowrie running:

```bash
# 1. Launch labelled attacks and collect data (24 rounds across different simulated hours)
./run_collection.sh 24

#    or run the pieces yourself
python attack_simulator.py --target 127.0.0.1 --port 2222 --rounds 8
python collect_data.py --duration 600 --interval 1.0 --fake-hour 23

# 2. Train RF, XGBoost, the stacking ensemble and the LSTM (exported to TFLite)
python train_models.py

# 3. Reproduce the ablation study and the tables above
python deployment/ablation_study.py

# 4. Live detection
python deployment/inference_pi.py --interval 5
```

On the Pi, also install the runtime and hardware packages: `pip install numpy pandas scikit-learn tflite-runtime adafruit-circuitpython-ina219`, and enable 1-Wire and I2C. [DEPLOYMENT.md](DEPLOYMENT.md) covers Cowrie and sensor setup.

> Trained models (`models/*.pkl`, `*.tflite`) and the raw CSV are not committed. `train_models.py` writes them into `models/`.

## Hardware

| Component | Interface | Role |
|---|---|---|
| Raspberry Pi 5 | – | Honeypot host and edge inference |
| Cowrie | SSH/Telnet, port 2222 | Captures logins, commands and downloads |
| DS18B20 ×2 | 1-Wire GPIO | Temperature |
| INA219 | I2C | Voltage, current and power draw |

## Project structure

```
iot-honeypot-ml/
├── attack_simulator.py      # SSH attack generator + ground-truth log
├── collect_data.py          # Cowrie + sensor collector with ground-truth labelling
├── run_collection.sh        # multi-round collection across simulated hours
├── train_models.py          # training pipeline: RF, XGBoost, stacking, LSTM → TFLite
├── deployment/
│   ├── inference_pi.py      # live detection on the Pi (--simulate for testing)
│   ├── sensor_reader.py     # DS18B20 + INA219 drivers
│   ├── cowrie_parser.py     # Cowrie log → session features
│   └── ablation_study.py    # feature-set and model comparison
├── utils/feature_engineering.py
├── dataset/                 # ground truth, results and ablation JSON
├── models/                  # trained models (generated) + metrics
└── training/                # earlier synthetic-data pipeline (v1)
```

## Limitations

- **Controlled traffic.** Attacks come from the simulator, not the open internet. Real attackers will be noisier and more varied.
- **One device.** All data comes from a single Pi, so sensor baselines are specific to that hardware.
- **Synthetic v1 results.** `models/rf_metrics.json` and `models/lstm_metrics.json` (≈100%) come from the earlier synthetic pipeline in `training/`, not from the real-data results above.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © 2026 Preet Parekh
