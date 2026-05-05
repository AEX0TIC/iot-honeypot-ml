# Deployment Guide

## Overview

This guide covers deploying the IoT Honeypot ML system to edge devices (Raspberry Pi) for real-time attack detection.

## Prerequisites

- Raspberry Pi 4 (2GB+ RAM recommended)
- Raspbian OS (Bullseye or later)
- Python 3.8+
- GPIO sensors connected
- Internet connection

## Hardware Setup

### Raspberry Pi Configuration

```bash
# SSH into Pi
ssh pi@raspberry.local

# Update system
sudo apt update && sudo apt upgrade -y

# Install Python and dependencies
sudo apt install python3-pip python3-dev python3-venv git -y

# Install GPIO libraries
sudo apt install python3-gpiozero python3-rpi.gpio -y

# Enable SPI/I2C (for sensors)
sudo raspi-config
# Select: Interface Options → SPI → Yes
#         Interface Options → I2C → Yes
```

### Sensor Wiring

Connect sensors to Raspberry Pi GPIO:

```
Temperature (DHT22):
  ├─ VCC → Pin 1 (3.3V)
  ├─ GND → Pin 6 (GND)
  └─ DAT → Pin 11 (GPIO17)

Voltage Sensor (ACS712):
  ├─ 5V → Pin 2 (5V)
  ├─ GND → Pin 9 (GND)
  └─ OUT → Pin 13 (GPIO27, ADC A0)

Current Sensor (ADS1115 ADC):
  ├─ VCC → Pin 1 (3.3V)
  ├─ GND → Pin 6 (GND)
  ├─ SCL → Pin 5 (GPIO3)
  └─ SDA → Pin 3 (GPIO2)
```

## Installation on Edge Device

### 1. Clone Repository

```bash
cd /home/pi
git clone https://github.com/AEX0TIC/iot-honeypot-ml.git
cd iot-honeypot-ml
```

### 2. Setup Python Environment

```bash
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Install edge-specific packages
pip install tensorflow-lite  # For TFLite inference
pip install adafruit-circuitpython-ads1x15  # For ADC
```

### 3. Copy Models

```bash
# Download trained models from development machine
scp user@desktop:path/to/models/*.tflite models/
scp user@desktop:path/to/models/*.json models/
```

## Deployment Configuration

### Create `.env` File

```bash
cat > .env << EOF
# Deployment settings
DEPLOYMENT_MODE=production
LOG_LEVEL=INFO
MODEL_THRESHOLD=0.5
INFERENCE_INTERVAL=5  # seconds

# Sensor calibration (adjust based on your hardware)
TEMP_OFFSET=0.0
VOLTAGE_SCALE=1.0
CURRENT_SCALE=1.0
POWER_SCALE=1.0

# Alert settings
ALERT_WEBHOOK="http://your-server:5000/alert"
ALERT_EMAIL="admin@example.com"
SLACK_WEBHOOK="https://hooks.slack.com/services/YOUR/WEBHOOK/URL"

# Data collection
COWRIE_LOG="/var/lib/docker/volumes/.../log/cowrie/cowrie.json"
INFERENCE_LOG="/home/pi/iot-honeypot-ml/logs/inference.jsonl"
EOF
```

### Configure Systemd Service

```bash
# Create service file
sudo tee /etc/systemd/system/iot-honeypot-ml.service > /dev/null << EOF
[Unit]
Description=IoT Honeypot ML Inference Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/iot-honeypot-ml
Environment="PATH=/home/pi/iot-honeypot-ml/venv/bin"
ExecStart=/home/pi/iot-honeypot-ml/venv/bin/python deployment/inference_pi.py

# Restart on failure
Restart=on-failure
RestartSec=30

# Logging
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

# Enable and start service
sudo systemctl enable iot-honeypot-ml.service
sudo systemctl start iot-honeypot-ml.service

# Check status
sudo systemctl status iot-honeypot-ml.service
journalctl -u iot-honeypot-ml.service -f  # Follow logs
```

## Running Inference

### Method 1: Systemd Service (Recommended)

```bash
# Already running via systemd
# Monitor logs
sudo journalctl -u iot-honeypot-ml.service -f

# Stop service
sudo systemctl stop iot-honeypot-ml.service

# Restart service
sudo systemctl restart iot-honeypot-ml.service
```

### Method 2: Manual Execution

```bash
# Activate virtual environment
source venv/bin/activate

# Run inference
python deployment/inference_pi.py \
  --model models/lstm_attack_model.tflite \
  --threshold 0.5 \
  --log-file logs/inference_pi.jsonl
```

### Method 3: Docker Container

```bash
# Build image
docker build -t iot-honeypot-ml:latest .

# Run container
docker run -d \
  --name iot-honeypot-ml \
  --restart always \
  -v /var/lib/docker/volumes/.../log/cowrie:/data/cowrie:ro \
  -v $(pwd)/logs:/app/logs \
  -v $(pwd)/models:/app/models:ro \
  --device /dev/mem \
  --privileged \
  iot-honeypot-ml:latest
```

## Monitoring & Alerting

### View Real-time Predictions

```bash
# Watch inference output
tail -f logs/inference_pi.jsonl | jq '{timestamp, prediction, label}'

# Count attacks detected today
jq 'select(.label=="attack")' logs/inference_pi.jsonl | wc -l
```

### Set Up Alerts

```python
# In deployment/inference_pi.py, add webhook call on detection:

import requests

def send_alert(prediction, confidence):
    if prediction > THRESHOLD:
        payload = {
            'timestamp': datetime.now().isoformat(),
            'confidence': confidence,
            'model': 'lstm'
        }
        requests.post(ALERT_WEBHOOK, json=payload)
```

### Integrate with Monitoring Tools

**Prometheus**:
```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'iot-honeypot'
    static_configs:
      - targets: ['raspberry.local:9100']
```

**Grafana**: Import dashboards from `deployment/grafana_dashboards/`

## Performance Optimization

### Reduce Inference Latency

```python
# Use GPU acceleration (if available)
import tensorflow as tf
tf.config.gpu.set_memory_growth(gpu, True)

# Quantize model further
converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]
```

### Reduce Memory Footprint

```bash
# Monitor memory usage
free -h
watch -n 1 'ps aux | grep python'

# If constrained:
# - Use smaller batch size
# - Prune model
# - Use distilled model variant
```

## Troubleshooting

### Model Loading Issues

```bash
# Verify TFLite model
python << EOF
import tensorflow as tf
interpreter = tf.lite.Interpreter("models/lstm_attack_model.tflite")
interpreter.allocate_tensors()
print("Model OK")
EOF
```

### GPIO Permission Errors

```bash
# Add pi user to gpio group
sudo usermod -a -G gpio pi

# Or run with sudo (not recommended)
sudo python deployment/inference_pi.py
```

### Cowrie Log Not Found

```bash
# Check Docker volume
sudo ls -la /var/lib/docker/volumes/*/

# Or use local copy
python deployment/cowrie_parser.py --local
```

### Memory Issues During Inference

```bash
# Check available RAM
free -h

# Kill unnecessary processes
ps aux | grep -E 'browser|X11'
sudo pkill -f unused_service

# Reduce model batch size
BATCH_SIZE=1  # In inference script
```

## Updating Models

```bash
# On development machine, train new model
python train_models.py

# Transfer to Pi
scp models/lstm_attack_model.tflite pi@raspberry.local:iot-honeypot-ml/models/

# Restart service
ssh pi@raspberry.local 'sudo systemctl restart iot-honeypot-ml'
```

## Data Collection & Feedback Loop

```bash
# Collect anomalies for retraining
python deployment/inference_pi.py --save-anomalies logs/anomalies.csv

# Send back to development machine for review
scp pi@raspberry.local:iot-honeypot-ml/logs/anomalies.csv data/

# Retrain with new data
python train_models.py --include-anomalies
```

## Next Steps

1. Verify sensor readings: `python -c "from deployment.sensor_reader import get_sensor_features; print(get_sensor_features())"`
2. Test model inference: `python deployment/inference_pi.py --test`
3. Monitor in production: `sudo journalctl -u iot-honeypot-ml.service -f`
4. Set up alerts for anomalies
5. Establish feedback loop for continuous improvement

## Support

For deployment issues:
- Check systemd logs: `journalctl -u iot-honeypot-ml.service`
- Review application logs: `tail -f logs/inference_pi.jsonl`
- Test components individually: `python -c "from deployment import *; test()"`
