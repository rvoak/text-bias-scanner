"""Main scanner class for detecting bias in text data."""

import logging
from typing import Dict, List, Any, Optional

from .types import BiasReport, ScanConfig
from .detectors import BiasDetectorRegistry
from .metrics import MetricsCalculator
from .exceptions import (
    InvalidInputError, 
    InsufficientDataError, 
    BiasDetectionError
)


logger = logging.getLogger(__name__)


class TextBiasScanner:
    """Main class for scanning text data for potential biases."""
    
    def __init__(self, config: Optional[ScanConfig] = None):
        """Initialize the scanner with optional configuration."""
        self.config = config or ScanConfig()
        self.detector_registry = BiasDetectorRegistry()
        self.metrics_calculator = MetricsCalculator()
        logger.info("TextBiasScanner initialized")
    
    def scan_texts(self, texts: List[str]) -> BiasReport:
        """Scan a list of texts for bias patterns.
        
        Args:
            texts: List of text strings to analyze
            
        Returns:
            BiasReport containing detected biases and metrics
            
        Raises:
            InvalidInputError: If input is invalid
            InsufficientDataError: If not enough data for analysis
            BiasDetectionError: If detection process fails
        """
        try:
            # Validate input
            self._validate_input(texts)
            
            logger.info(f"Starting bias scan on {len(texts)} texts")
            
            # Detect biases using all registered detectors
            detected_biases = []
            for detector_name in self.config.enabled_detectors:
                try:
                    detector = self.detector_registry.get_detector(detector_name)
                    biases = detector.detect(texts)
                    detected_biases.extend(biases)
                except Exception as e:
                    logger.warning(f"Detector {detector_name} failed: {str(e)}")
                    continue
            
            # Calculate metrics
            metrics = self.metrics_calculator.calculate_metrics(
                texts, detected_biases
            )
            
            # Create bias report
            report = BiasReport(
                total_texts=len(texts),
                detected_biases=detected_biases,
                metrics=metrics,
                config=self.config
            )
            
            logger.info(f"Bias scan completed. Found {len(detected_biases)} potential biases")
            return report
            
        except (InvalidInputError, InsufficientDataError) as e:
            logger.error(f"Input validation error: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during bias scanning: {str(e)}")
            raise BiasDetectionError(f"Failed to complete bias scan: {str(e)}") from e
    
    def _validate_input(self, texts: List[str]) -> None:
        """Validate input texts.
        
        Args:
            texts: List of text strings to validate
            
        Raises:
            InvalidInputError: If input is invalid
            InsufficientDataError: If insufficient data
        """
        if not isinstance(texts, list):
            raise InvalidInputError("Input must be a list of strings")
        
        if not texts:
            raise InsufficientDataError("No texts provided for analysis")
        
        if len(texts) < self.config.min_texts_required:
            raise InsufficientDataError(
                f"Minimum {self.config.min_texts_required} texts required, got {len(texts)}"
            )
        
        # Check for valid string content
        valid_texts = [t for t in texts if isinstance(t, str) and t.strip()]
        if len(valid_texts) < len(texts) * 0.8:  # Allow up to 20% invalid texts
            raise InvalidInputError(
                "Too many invalid or empty texts in input data"
            )
    
    def update_config(self, **kwargs) -> None:
        """Update scanner configuration.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                logger.info(f"Updated config: {key} = {value}")
            else:
                logger.warning(f"Unknown config parameter: {key}")
