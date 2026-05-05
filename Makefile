.PHONY: help install install-dev test format lint clean clean-all run train evaluate deploy docker-build docker-run

# Default target
help:
	@echo "IoT Honeypot ML - Development Commands"
	@echo "========================================"
	@echo ""
	@echo "Setup:"
	@echo "  make install          Install dependencies"
	@echo "  make install-dev      Install dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make format           Format code with black and isort"
	@echo "  make lint             Run linting checks"
	@echo "  make test             Run test suite"
	@echo "  make clean            Remove cache and build files"
	@echo ""
	@echo "Project:"
	@echo "  make run              Run data collection"
	@echo "  make train            Train models"
	@echo "  make evaluate         Generate evaluation report"
	@echo "  make deploy           Deploy to edge device"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build     Build Docker image"
	@echo "  make docker-run       Run Docker container"
	@echo "  make docker-stop      Stop Docker container"

# Installation targets
install:
	python -m venv venv
	. venv/Scripts/activate && pip install --upgrade pip
	. venv/Scripts/activate && pip install -r requirements.txt

install-dev:
	python -m venv venv
	. venv/Scripts/activate && pip install --upgrade pip
	. venv/Scripts/activate && pip install -r requirements.txt -r requirements-dev.txt
	. venv/Scripts/activate && pre-commit install

# Code quality targets
format:
	black .
	isort . --profile black

lint:
	flake8 . --max-line-length=100
	black --check .
	isort . --profile black --check-only

test:
	pytest tests/ -v --cov=. --cov-report=html --cov-report=term-missing

# Cleanup targets
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
	find . -type d -name '*.egg-info' -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .coverage htmlcov dist build

clean-all: clean
	rm -rf venv .venv

# Project targets
run:
	. venv/Scripts/activate && python collect_data.py --duration 600

run-extended:
	. venv/Scripts/activate && python collect_data.py --duration 0  # Infinite

train:
	. venv/Scripts/activate && python train_models.py

evaluate:
	. venv/Scripts/activate && python generate_final_report.py

deploy:
	. venv/Scripts/activate && python deployment/inference_pi.py

# Docker targets
docker-build:
	docker build -t iot-honeypot-ml:latest .

docker-run:
	docker-compose up -d

docker-stop:
	docker-compose down

docker-logs:
	docker-compose logs -f ml-inference

# Development helpers
dev:
	. venv/Scripts/activate && python -m jupyter notebook

ipython:
	. venv/Scripts/activate && python -m IPython

# Git targets
git-commit-all:
	git add .
	git commit -m "Update: $(shell date +'%Y-%m-%d %H:%M:%S')"

git-push:
	git push origin master

# Setup targets for new machine
setup: install-dev
	@echo "✓ Development environment ready!"
	@echo "Activate with: . venv/Scripts/activate"

setup-production: install
	@echo "✓ Production environment ready!"
	@echo "Run with: python deploy.py"

# Info targets
info:
	@echo "Python version:"
	python --version
	@echo ""
	@echo "Installed packages:"
	pip list | grep -E "tensorflow|keras|sklearn|pandas|numpy"

size:
	@echo "Dataset sizes:"
	ls -lh dataset/
	@echo ""
	@echo "Model sizes:"
	ls -lh models/

# Performance profiling
profile-cpu:
	. venv/Scripts/activate && python -m cProfile -s cumulative train_models.py 2>&1 | head -20

profile-memory:
	. venv/Scripts/activate && python -m memory_profiler train_models.py

# Debugging
debug-sensors:
	. venv/Scripts/activate && python -c "from deployment.sensor_reader import get_sensor_features; print(get_sensor_features())"

debug-model:
	. venv/Scripts/activate && python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}'); print(f'GPU: {tf.config.list_physical_devices(\"GPU\")}')"

# Documentation
docs-build:
	. venv/Scripts/activate && mkdocs build

docs-serve:
	. venv/Scripts/activate && mkdocs serve

# CI/CD simulation
ci-test: lint test
	@echo "✓ CI checks passed!"

# Requirements update
update-requirements:
	. venv/Scripts/activate && pip list --outdated
	@echo "Update with: pip install -U <package>"

freeze-requirements:
	. venv/Scripts/activate && pip freeze > requirements-frozen.txt

.DEFAULT_GOAL := help
