# Quick Start Guide

## Prerequisites

- Python 3.8+
- Raspberry Pi 4 (for deployment) or Linux machine (for development)
- Cowrie SSH honeypot running
- GPIO sensors (temperature, voltage, current)

## Installation

```bash
# Clone repository
git clone https://github.com/AEX0TIC/iot-honeypot-ml.git
cd iot-honeypot-ml

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or use installation script
chmod +x install.ps1
./install.ps1
```

## Basic Usage

### 1. Collect Data

```bash
# Collect for 10 minutes
python collect_data.py --duration 600 --interval 1.0

# Simulate different times of day
python collect_data.py --duration 300 --fake-hour 14
python collect_data.py --duration 300 --fake-hour 23  # Night time
```

Output: `dataset/honeypot_dataset.csv`

### 2. Train Models

```bash
# Train both LSTM and Random Forest
python train_models.py

# Expected output:
# - models/lstm_attack_model.h5
# - models/lstm_attack_model.tflite
# - models/rf_metrics.json
```

### 3. Evaluate Performance

```bash
# Generate comprehensive report
python generate_final_report.py

# Opens report with visualizations
```

### 4. Deploy to Edge

```bash
# On Raspberry Pi
python deployment/inference_pi.py --model models/lstm_attack_model.tflite

# Real-time inference and alerting
# Check logs at: logs/live_inference_output.txt
```

## Configuration

### Environment Variables

```bash
# Sensor calibration
export TEMP_OFFSET=2.5
export VOLTAGE_SCALE=1.0
export CURRENT_SCALE=1.0
export POWER_SCALE=1.0

# Model settings
export MODEL_THRESHOLD=0.5  # Detection confidence
export BATCH_SIZE=32
export EPOCHS=50
```

### Modify Paths

Edit the top of each script:

```python
# In collect_data.py
COWRIE_LOG_PATHS = ["/path/to/cowrie.json", ...]
OUTPUT_FILE = "/path/to/dataset/honeypot_dataset.csv"

# In train_models.py
DATASET_PATH = "dataset/honeypot_dataset.csv"
MODEL_SAVE_PATH = "models/"
```

## Project Structure

```
iot-honeypot-ml/
├── collect_data.py           # Main data collection
├── attack_simulator.py        # Generate attack patterns
├── train_models.py            # Train LSTM + RF
├── generate_final_report.py   # Evaluation reports
├── training/                  # Training utilities
│   ├── preprocess.py
│   ├── train_lstm.py
│   ├── train_rf.py
│   └── generate_dataset.py
├── deployment/                # Edge inference
│   ├── sensor_reader.py
│   ├── inference_pi.py
│   ├── cowrie_parser.py
│   └── ablation_study.py
├── utils/                     # Helper functions
│   └── feature_engineering.py
├── models/                    # Trained models
├── dataset/                   # Training data
└── logs/                      # Execution logs
```

## Common Tasks

### Check Data Collection Status

```bash
# Monitor CSV growth
watch -n 5 wc -l dataset/honeypot_dataset.csv

# View recent entries
tail -20 dataset/honeypot_dataset.csv
```

### Analyze Model Performance

```python
import json

with open('models/lstm_metrics.json') as f:
    metrics = json.load(f)
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
```

### Troubleshooting

**Problem**: Cowrie log not found
```bash
# Check if Cowrie is running
docker ps | grep cowrie
# Or check local path
ls -lh /var/lib/docker/volumes/.../log/cowrie/
```

**Problem**: Sensor read errors
```bash
# Test GPIO access
python -c "from deployment.sensor_reader import get_sensor_features; print(get_sensor_features())"
```

**Problem**: CUDA out of memory (LSTM training)
```bash
# Reduce batch size in train_models.py
BATCH_SIZE = 16  # Instead of 32
```

## Next Steps

1. Read [ARCHITECTURE.md](ARCHITECTURE.md) for system design
2. Check [deployment/](deployment/) for edge device setup
3. Review [training/](training/) for model customization
4. See [README.md](README.md) for full documentation

## Support

For issues or questions:
1. Check existing GitHub issues
2. Review log files in `logs/` directory
3. Enable verbose mode: `--debug` flag (where available)

## License

See LICENSE file in repository
