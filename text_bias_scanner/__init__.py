"""
Text Bias Scanner - A lightweight tool to detect and flag potential biases in text datasets.

This package provides comprehensive bias detection, visualization, and mitigation
functionalities for text datasets used in machine learning.
"""

__version__ = "0.1.0"
__author__ = "Text Bias Scanner Team"
__email__ = "contact@textbiasscanner.org"

# Core imports for easy access
from .scanner import BiasScanner
from .types import BiasReport, BiasScore, TextSample
from .detectors import (
    GenderBiasDetector,
    RacialBiasDetector,
    AgeBiasDetector,
    ReligiousBiasDetector,
    SocioeconomicBiasDetector,
)
from .visualizations import BiasVisualizer
from .mitigation import BiasMitigator
from .metrics import BiasMetrics
from .bias_types import BiasType
from .utils import load_text_data, preprocess_text

# Package metadata
__all__ = [
    # Core classes
    "BiasScanner",
    "BiasReport",
    "BiasScore",
    "TextSample",
    "BiasVisualizer",
    "BiasMitigator",
    "BiasMetrics",
    "BiasType",
    # Detectors
    "GenderBiasDetector",
    "RacialBiasDetector",
    "AgeBiasDetector",
    "ReligiousBiasDetector",
    "SocioeconomicBiasDetector",
    # Utilities
    "load_text_data",
    "preprocess_text",
    # Package info
    "__version__",
    "__author__",
    "__email__",
]

# Package-level configuration
DEFAULT_BIAS_THRESHOLD = 0.7
SUPPORTED_BIAS_TYPES = [
    "gender",
    "racial", 
    "age",
    "religious",
    "socioeconomic"
]

# Version check for Python
import sys
if sys.version_info < (3, 8):
    raise RuntimeError(
        "text-bias-scanner requires Python 3.8 or higher. "
        f"Current version: {sys.version_info.major}.{sys.version_info.minor}"
    )


def quick_scan(text_data, bias_types=None, threshold=None):
    """
    Quick bias scan function for convenience.
    
    Args:
        text_data: Text data to scan (list of strings or file path)
        bias_types: List of bias types to check (default: all supported types)
        threshold: Bias detection threshold (default: 0.7)
    
    Returns:
        BiasReport: Comprehensive bias analysis report
        
    Example:
        >>> import text_bias_scanner as tbs
        >>> report = tbs.quick_scan(["Sample text", "Another text"])
        >>> print(f"Average bias score: {report.average_bias_score}")
    """
    if isinstance(text_data, (str, list)):
        if isinstance(text_data, str):
            # Assume it's a file path
            text_data = load_text_data(text_data)
    
    scanner = BiasScanner(threshold=threshold or DEFAULT_BIAS_THRESHOLD)
    return scanner.scan_dataset(
        text_data, 
        bias_types=bias_types or SUPPORTED_BIAS_TYPES
    )
