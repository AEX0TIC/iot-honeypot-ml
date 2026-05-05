# IoT Honeypot ML - Architecture & Design

## System Overview

```
┌─────────────────────────────────────────────────────────┐
│           IoT Honeypot ML System                         │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Data Collection Layer                                   │
│  ├─ Cowrie SSH/Telnet Honeypot ──→ cowrie.json         │
│  └─ Sensor Reader (RPi GPIO) ────→ Features (CSV)       │
│                                                          │
│  Feature Engineering Layer                               │
│  ├─ Session-based Features                              │
│  │  (login attempts, commands, IPs, ports)              │
│  └─ Sensor Features                                     │
│     (temperature, voltage, current, power)              │
│                                                          │
│  Labeling Layer                                          │
│  └─ Ground-Truth Time Windows ──→ Labels                │
│                                                          │
│  Model Training Layer                                    │
│  ├─ LSTM (Temporal patterns)                            │
│  └─ Random Forest (Feature importance)                  │
│                                                          │
│  Inference & Deployment Layer                           │
│  ├─ Edge Inference (Raspberry Pi)                       │
│  ├─ Real-time Detection                                 │
│  └─ Alerting System                                     │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

## Module Organization

```
collect_data.py
├── CowrieLogTailer (tails honeypot logs)
├── GroundTruthResolver (matches timestamps to labels)
└── Main collection loop (sensor polling)

train_models.py
├── Data loading & preprocessing
├── LSTM model training
├── Random Forest training
└── Metrics aggregation

deployment/
├── sensor_reader.py (GPIO, analog reads)
├── inference_pi.py (edge inference)
├── cowrie_parser.py (honeypot log analysis)
└── ablation_study.py (model performance analysis)
```

## Data Flow

```
Honeypot Events (Cowrie)
        ↓
Session Features Extracted
        ↓
Combined with Sensor Data
        ↓
Ground-Truth Labels Applied
        ↓
Training Dataset (CSV)
        ↓
Model Training (LSTM + RF)
        ↓
Model Evaluation
        ↓
Edge Deployment (TFLite)
        ↓
Real-time Attack Detection
```

## Key Features

1. **Ground-Truth Labeling**: Attacks are labeled via explicit time windows, not derived features
2. **Multi-Modal Input**: Combines network (Cowrie) and sensor (GPIO) data
3. **Dual Models**: LSTM for temporal patterns, RF for interpretability
4. **Edge Deployment**: TFLite quantization for Raspberry Pi
5. **Ablation Testing**: Systematic feature importance analysis

## Feature Engineering

### Network Features (from Cowrie)
- Login attempts / failed logins
- Unique usernames / passwords
- Commands executed
- Session duration
- Source/destination IP and port diversity

### Sensor Features (GPIO/ADC)
- Temperature (°C)
- Voltage (V)
- Current (mA)
- Power (mW)

### Temporal Features
- Hour of day (0-23)
- Is night (binary: 22-6)

## Model Architecture

### LSTM (Sequence Model)
```
Input (seq_len, 10 features)
  ↓
LSTM(128 units, return_sequences=True)
  ↓
LSTM(64 units)
  ↓
Dense(32, relu)
  ↓
Dropout(0.3)
  ↓
Dense(1, sigmoid) → Binary output
```

### Random Forest
```
Input (10 features)
  ↓
100 Decision Trees
  ↓
Max Depth: 20
  ↓
Majority Voting
  ↓
Class probability output
```

## Training Pipeline

1. **Data Collection** (`collect_data.py`)
   - Runs continuously, appends to dataset
   - ~100 rows/hour with current config

2. **Preprocessing** (`training/preprocess.py`)
   - Normalization (StandardScaler)
   - Handling missing values
   - Train/test split

3. **Model Training** (`train_models.py`)
   - Hyperparameter tuning
   - Cross-validation
   - Early stopping for LSTM

4. **Evaluation** (`generate_final_report.py`)
   - Accuracy, Precision, Recall, F1
   - ROC-AUC curves
   - Confusion matrices

5. **Deployment** (`deployment/inference_pi.py`)
   - Load TFLite model
   - Real-time inference
   - Alert generation

## Performance Targets

- **Accuracy**: > 95%
- **Precision**: > 93% (minimize false positives)
- **Recall**: > 90% (catch most attacks)
- **Inference Latency**: < 50ms on Raspberry Pi 4

## Extensibility

- Add new sensor types → update `sensor_reader.py`
- Add attack patterns → modify `attack_simulator.py`
- Add features → update feature engineering pipeline
- Experiment with models → add to `training/`
