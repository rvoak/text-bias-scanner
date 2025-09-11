"""
Text Bias Scanner - A tool for detecting biases in text datasets.

This package provides functionality to identify demographic, cultural,
and sentiment biases in training data to improve ML model fairness.
"""

from .scanner import BiasScanner
from .types import BiasResult, BiasCategory
from .dashboard import create_dashboard

__version__ = "0.1.0"
__all__ = ["BiasScanner", "BiasResult", "BiasCategory", "create_dashboard"]
