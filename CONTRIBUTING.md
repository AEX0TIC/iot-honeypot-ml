# Contributing to IoT Honeypot ML

Thank you for your interest in contributing to this project! This guide outlines how to get started.

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Help others learn and grow
- Respect intellectual property

## Getting Started

### Fork and Clone

```bash
# Fork on GitHub, then clone your fork
git clone https://github.com/YOUR_USERNAME/iot-honeypot-ml.git
cd iot-honeypot-ml

# Add upstream remote
git remote add upstream https://github.com/AEX0TIC/iot-honeypot-ml.git
```

### Setup Development Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install with dev dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8

# Install pre-commit hooks
pre-commit install
```

## Development Workflow

### 1. Create Feature Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/issue-description
```

### 2. Make Changes

Follow these guidelines:
- Keep functions small and focused
- Add docstrings to all functions
- Write unit tests for new features
- Follow PEP 8 style guide

### 3. Code Quality

```bash
# Format code
black .

# Check style
flake8 --max-line-length=100

# Run tests
pytest tests/ -v --cov=.
```

### 4. Commit with Meaningful Messages

```bash
# Follow conventional commits format
git commit -m "feat: Add new feature description

- Detail about change 1
- Detail about change 2"

# Types: feat, fix, docs, style, refactor, test, build, chore
```

### 5. Push and Create PR

```bash
git push origin feature/your-feature-name
```

Then open a Pull Request on GitHub with:
- Clear title and description
- Reference to related issues (#123)
- Screenshots if UI-related
- Test results

## Areas for Contribution

### 1. Model Improvements
- [ ] Test new architectures (Transformers, 1D-CNN)
- [ ] Implement ensemble methods
- [ ] Optimize inference latency
- [ ] Explore federated learning

### 2. Data Collection
- [ ] Add more sensor types
- [ ] Improve Cowrie parser
- [ ] Implement data augmentation
- [ ] Create synthetic datasets

### 3. Deployment
- [ ] Add support for other edge devices (Jetson Nano, Arduino)
- [ ] Implement OTA model updates
- [ ] Add containerization (Docker/Kubernetes)
- [ ] Create monitoring dashboards

### 4. Documentation
- [ ] Improve docstrings
- [ ] Add tutorials
- [ ] Create troubleshooting guides
- [ ] Translate documentation

### 5. Testing
- [ ] Write unit tests (target: >80% coverage)
- [ ] Add integration tests
- [ ] Create end-to-end tests
- [ ] Performance benchmarking

## Reporting Issues

### Bug Reports

Include:
- Python version and OS
- Steps to reproduce
- Expected vs actual behavior
- Error messages/logs
- Relevant code snippets

```
Title: [BUG] Brief description

Environment:
- OS: Windows 10
- Python: 3.9
- GPU: NVIDIA GTX 1080

Steps to Reproduce:
1. Run `python train_models.py`
2. Wait for epoch 5
3. ...

Expected:
Model should complete training

Actual:
CUDA out of memory error

Error Log:
[paste full error here]
```

### Feature Requests

Include:
- Use case and motivation
- Proposed solution
- Alternative approaches considered
- Expected benefits

```
Title: [FEATURE] Brief description

Motivation:
Current system lacks X, which would help with Y

Proposed Solution:
Implement Z by...

Benefits:
- Improves performance by X%
- Reduces memory by Y%
- Easier to use
```

## Testing Guidelines

### Unit Tests

```python
# tests/test_feature_engineering.py
import pytest
from utils.feature_engineering import normalize_features

def test_normalize_features_scale():
    features = [1.0, 2.0, 3.0]
    normalized = normalize_features(features)
    assert max(normalized) <= 1.0
    assert min(normalized) >= 0.0

def test_normalize_features_empty():
    with pytest.raises(ValueError):
        normalize_features([])
```

### Run Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_feature_engineering.py

# Run with coverage
pytest --cov=. --cov-report=html

# Run in parallel
pytest -n auto
```

## Documentation

### Update Docstrings

```python
def extract_network_features(session_events):
    """
    Extract network-based features from Cowrie session events.
    
    Parameters
    ----------
    session_events : list of dict
        Cowrie event dictionaries for a session
    
    Returns
    -------
    dict
        Features: login_attempts, commands_executed, etc.
    
    Raises
    ------
    ValueError
        If session_events is empty
    
    Examples
    --------
    >>> events = [{'eventid': 'login.success', 'username': 'admin'}]
    >>> features = extract_network_features(events)
    >>> features['login_attempts']
    1
    """
```

### Add to README

Significant changes should be documented:

```markdown
### New Feature X

Brief description of feature and use case.

**Usage:**
```bash
python script.py --new-flag value
```
**Example Output:**
```
...
```
```

## Release Process

1. Bump version in `__version__.py`
2. Update `CHANGELOG.md`
3. Create release branch: `git checkout -b release/v1.2.3`
4. Create GitHub release with notes
5. Merge to main

## Code Review Process

- All PRs require at least 1 approval
- Address reviewer comments constructively
- Discuss disagreements respectfully
- Request changes if needed after updates

## Questions?

- Check existing issues and discussions
- Ask on GitHub Discussions
- Contact maintainers

## Thank You!

Your contributions make this project better for everyone. 🎉
