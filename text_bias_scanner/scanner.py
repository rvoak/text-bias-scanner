"""Main scanner module for text bias detection."""

from typing import List, Dict, Any, Optional
import concurrent.futures
from dataclasses import dataclass
import logging

from .types import BiasReport, BiasScore, BiasType
from .detectors import (
    GenderBiasDetector,
    RacialBiasDetector,
    AgeBiasDetector,
    SocioeconomicBiasDetector
)
from .metrics import BiasMetrics
from .utils import preprocess_text, chunk_text


@dataclass
class ScanConfig:
    """Configuration for bias scanning."""
    batch_size: int = 100
    parallel_workers: int = 4
    min_confidence: float = 0.6
    enable_preprocessing: bool = True
    detector_weights: Optional[Dict[str, float]] = None


class BiasScanner:
    """Main class for detecting biases in text datasets."""
    
    def __init__(self, config: Optional[ScanConfig] = None):
        """Initialize the bias scanner.
        
        Args:
            config: Configuration for the scanner
        """
        self.config = config or ScanConfig()
        self.logger = logging.getLogger(__name__)
        
        # Initialize detectors
        self._init_detectors()
        
        # Initialize metrics calculator
        self.metrics = BiasMetrics()
    
    def _init_detectors(self):
        """Initialize all bias detectors."""
        self.detectors = {
            BiasType.GENDER: GenderBiasDetector(),
            BiasType.RACIAL: RacialBiasDetector(),
            BiasType.AGE: AgeBiasDetector(),
            BiasType.SOCIOECONOMIC: SocioeconomicBiasDetector()
        }
        
        # Set detector weights if provided
        if self.config.detector_weights:
            for bias_type, weight in self.config.detector_weights.items():
                if bias_type in self.detectors:
                    self.detectors[bias_type].set_weight(weight)
    
    def scan_text(self, text: str) -> BiasReport:
        """Scan a single text for biases.
        
        Args:
            text: Text to scan
            
        Returns:
            BiasReport containing detected biases
        """
        if self.config.enable_preprocessing:
            text = preprocess_text(text)
        
        bias_scores = []
        
        # Run all detectors
        for bias_type, detector in self.detectors.items():
            try:
                score = detector.detect(text)
                if score.confidence >= self.config.min_confidence:
                    bias_scores.append(score)
            except Exception as e:
                self.logger.warning(f"Detector {bias_type} failed: {e}")
        
        # Calculate overall metrics
        overall_score = self.metrics.calculate_overall_score(bias_scores)
        
        return BiasReport(
            text=text[:200] + "..." if len(text) > 200 else text,
            bias_scores=bias_scores,
            overall_score=overall_score,
            metadata={
                'text_length': len(text),
                'detectors_used': list(self.detectors.keys()),
                'config': self.config.__dict__
            }
        )
    
    def scan_dataset(self, texts: List[str]) -> List[BiasReport]:
        """Scan multiple texts for biases with parallel processing.
        
        Args:
            texts: List of texts to scan
            
        Returns:
            List of BiasReports
        """
        self.logger.info(f"Scanning {len(texts)} texts with {self.config.parallel_workers} workers")
        
        reports = []
        
        # Process texts in batches with parallel workers
        text_batches = [texts[i:i + self.config.batch_size] 
                       for i in range(0, len(texts), self.config.batch_size)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.config.parallel_workers) as executor:
            # Submit batches for processing
            future_to_batch = {
                executor.submit(self._process_batch, batch): batch 
                for batch in text_batches
            }
            
            # Collect results
            for future in concurrent.futures.as_completed(future_to_batch):
                try:
                    batch_reports = future.result()
                    reports.extend(batch_reports)
                except Exception as e:
                    self.logger.error(f"Batch processing failed: {e}")
        
        self.logger.info(f"Completed scanning. Generated {len(reports)} reports")
        return reports
    
    def _process_batch(self, batch: List[str]) -> List[BiasReport]:
        """Process a batch of texts.
        
        Args:
            batch: List of texts to process
            
        Returns:
            List of BiasReports for the batch
        """
        return [self.scan_text(text) for text in batch]
    
    def get_detector_stats(self) -> Dict[str, Any]:
        """Get statistics about detector performance.
        
        Returns:
            Dictionary with detector statistics
        """
        stats = {}
        for bias_type, detector in self.detectors.items():
            stats[bias_type.value] = {
                'total_detections': getattr(detector, 'detection_count', 0),
                'average_confidence': getattr(detector, 'avg_confidence', 0.0),
                'is_active': detector.is_active()
            }
        return stats
    
    def update_config(self, **kwargs):
        """Update scanner configuration.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                self.logger.info(f"Updated config: {key} = {value}")
            else:
                self.logger.warning(f"Unknown config parameter: {key}")