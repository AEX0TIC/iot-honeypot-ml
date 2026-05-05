# Models Directory

This directory contains trained ML models and their metadata:
- `lstm_attack_model.h5`: Keras LSTM model (full precision)
- `lstm_attack_model.tflite`: TensorFlow Lite quantized model (for edge devices)
- `lstm_metrics.json`: LSTM evaluation metrics
- `rf_metrics.json`: Random Forest evaluation metrics

## Model Details

### LSTM Attack Model
- Architecture: 2-layer LSTM with attention
- Input: 10 sensor/network features
- Output: Binary classification (attack/benign)
- Size: ~2.8 MB (H5), ~700 KB (TFLite)

### Random Forest Classifier
- Estimators: 100 trees
- Max depth: 20
- Input: Same 10 features
- Output: Binary classification with confidence scores

## Usage

```python
from tensorflow.keras.models import load_model
import numpy as np

# Load LSTM
model = load_model('lstm_attack_model.h5')
predictions = model.predict(X_test)

# For inference on Raspberry Pi
import tensorflow as tf
interpreter = tf.lite.Interpreter('lstm_attack_model.tflite')
```

## Notes

- Model files are ignored in .gitignore (large files)
- Metrics (JSON) are committed for tracking performance
- Use Git LFS to version models if needed
- Retrain after major data distribution changes
