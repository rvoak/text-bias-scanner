"""Text Bias Scanner - A lightweight tool to detect and flag potential biases in text datasets.

This package provides comprehensive bias detection, visualization, and mitigation
tools for text datasets used in machine learning applications.
"""

__version__ = "1.0.0"
__author__ = "Text Bias Scanner Team"
__email__ = "contact@textbiasscanner.org"
__license__ = "MIT"

from .scanner import BiasScanner
from .types import BiasReport, BiasScore, BiasCategory
from .exceptions import (
    BiasScannerError,
    InvalidDatasetError,
    BiasDetectionError,
    VisualizationError,
    MitigationError
)

# Main exports
__all__ = [
    "BiasScanner",
    "BiasReport", 
    "BiasScore",
    "BiasCategory",
    "BiasScannerError",
    "InvalidDatasetError",
    "BiasDetectionError",
    "VisualizationError",
    "MitigationError"
]

# Package metadata
__title__ = "text-bias-scanner"
__description__ = "A lightweight tool to detect and flag potential biases in text datasets"
__url__ = "https://github.com/textbiasscanner/text-bias-scanner"
__version_info__ = tuple(map(int, __version__.split(".")))
