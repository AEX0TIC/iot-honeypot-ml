# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial GitHub repository setup
- Complete data collection pipeline
- Attack simulator for generating labeled data
- LSTM and Random Forest model training
- Edge device inference (Raspberry Pi)
- Comprehensive documentation

## [0.1.0] - 2026-04-27

### Added
- Core data collection module with ground-truth labeling
- Attack simulation framework
- Feature engineering utilities for network and sensor data
- LSTM neural network model implementation
- Random Forest classifier model
- Model training and evaluation pipeline
- Cowrie honeypot log parsing
- Sensor data acquisition module
- TensorFlow Lite model quantization for edge deployment
- Ablation study framework for feature analysis
- Dataset generation and preprocessing tools
- Dataset relabeling utilities
- Final report generation with metrics
- Code export tools for documentation
- Complete directory structure and documentation
- Architecture documentation
- Quick start guide
- Deployment guide for edge devices
- Contributing guidelines
- Changelog

### Infrastructure
- Git repository initialization
- .gitignore configuration
- requirements.txt with all dependencies
- PowerShell installation script
- Shell-based data collection runner
- Directory-based organization

## Planned Features

### v0.2.0
- [ ] Support for additional sensor types (GPS, accelerometer)
- [ ] Real-time alert system with webhook integration
- [ ] Prometheus metrics export
- [ ] Grafana dashboard templates
- [ ] Docker container support
- [ ] Kubernetes deployment manifests

### v0.3.0
- [ ] Federated learning support
- [ ] Model ensemble techniques
- [ ] Transformer-based architecture
- [ ] Advanced feature engineering (wavelet transforms, etc.)
- [ ] Automated hyperparameter tuning with Optuna

### v0.4.0
- [ ] Web dashboard for monitoring
- [ ] API server for model inference
- [ ] Multi-device data aggregation
- [ ] Cloud model update mechanism
- [ ] Explainability tools (SHAP, LIME)

### v1.0.0
- [ ] Production-ready deployment
- [ ] Load testing at scale
- [ ] Compliance documentation (GDPR, etc.)
- [ ] Enterprise support and SLA
- [ ] Commercial licensing options

## Known Issues

- [ ] Sensor drift compensation needed for long-term deployments
- [ ] Memory optimization for Raspberry Pi Zero required
- [ ] Docker volume mounting issues on some systems
- [ ] Cowrie log format changes in newer versions

## Migration Guide

### From v0.0.0 to v0.1.0
- Dataset format changed: use `relabel_dataset.py` for old datasets
- Model API: import from `models/` instead of inline functions
- Configuration: use `.env` file instead of inline constants
