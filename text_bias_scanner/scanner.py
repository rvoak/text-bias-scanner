"""Core bias scanner implementation."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from .types import BiasResult, ScanConfig
from .detectors import BiasDetectorRegistry
from .metrics import BiasMetrics
from .utils import TextProcessor


class BaseBiasScanner(ABC):
    """Abstract base class for bias scanners."""
    
    def __init__(self, config: Optional[ScanConfig] = None):
        self.config = config or ScanConfig()
        self._detectors = BiasDetectorRegistry()
        self._metrics = BiasMetrics()
        self._processor = TextProcessor()
    
    @abstractmethod
    def scan_text(self, text: str) -> BiasResult:
        """Scan a single text for bias."""
        pass
    
    @abstractmethod
    def scan_dataset(self, texts: List[str]) -> List[BiasResult]:
        """Scan multiple texts for bias."""
        pass
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text before scanning."""
        return self._processor.clean_text(text)
    
    def _calculate_overall_score(self, dimension_scores: Dict[str, float]) -> float:
        """Calculate overall bias score from dimension scores."""
        return self._metrics.weighted_average(
            dimension_scores, 
            weights=self.config.dimension_weights
        )


class TextBiasScanner(BaseBiasScanner):
    """Main bias scanner implementation."""
    
    def __init__(self, config: Optional[ScanConfig] = None):
        super().__init__(config)
        self._setup_detectors()
    
    def _setup_detectors(self):
        """Initialize bias detectors based on configuration."""
        enabled_detectors = self.config.enabled_detectors or [
            'gender', 'racial', 'age', 'political', 'sentiment'
        ]
        
        for detector_name in enabled_detectors:
            self._detectors.register_detector(detector_name)
    
    def scan_text(self, text: str) -> BiasResult:
        """Scan a single text for potential biases.
        
        Args:
            text: The text to analyze
            
        Returns:
            BiasResult containing bias scores and details
        """
        preprocessed = self._preprocess_text(text)
        
        dimension_scores = {}
        detected_biases = []
        
        for detector in self._detectors.get_active_detectors():
            result = detector.detect(preprocessed)
            dimension_scores[detector.name] = result.score
            
            if result.biases:
                detected_biases.extend(result.biases)
        
        overall_score = self._calculate_overall_score(dimension_scores)
        
        return BiasResult(
            text=text,
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            detected_biases=detected_biases,
            metadata={
                'text_length': len(text),
                'preprocessed_length': len(preprocessed),
                'detector_count': len(self._detectors.get_active_detectors())
            }
        )
    
    def scan_dataset(self, texts: List[str]) -> List[BiasResult]:
        """Scan multiple texts for bias.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of BiasResult objects
        """
        results = []
        
        for i, text in enumerate(texts):
            try:
                result = self.scan_text(text)
                result.metadata['dataset_index'] = i
                results.append(result)
            except Exception as e:
                # Log error and continue with next text
                error_result = BiasResult(
                    text=text,
                    overall_score=0.0,
                    dimension_scores={},
                    detected_biases=[],
                    metadata={
                        'error': str(e),
                        'dataset_index': i
                    }
                )
                results.append(error_result)
        
        return results
    
    def get_summary_stats(self, results: List[BiasResult]) -> Dict[str, Any]:
        """Generate summary statistics from scan results.
        
        Args:
            results: List of BiasResult objects
            
        Returns:
            Dictionary with summary statistics
        """
        valid_results = [r for r in results if 'error' not in r.metadata]
        
        if not valid_results:
            return {'total_texts': len(results), 'valid_results': 0}
        
        scores = [r.overall_score for r in valid_results]
        
        return {
            'total_texts': len(results),
            'valid_results': len(valid_results),
            'mean_bias_score': sum(scores) / len(scores),
            'max_bias_score': max(scores),
            'min_bias_score': min(scores),
            'high_bias_count': sum(1 for s in scores if s > self.config.high_bias_threshold),
            'dimension_averages': self._calculate_dimension_averages(valid_results)
        }
    
    def _calculate_dimension_averages(self, results: List[BiasResult]) -> Dict[str, float]:
        """Calculate average scores per dimension."""
        dimension_totals = {}
        dimension_counts = {}
        
        for result in results:
            for dim, score in result.dimension_scores.items():
                dimension_totals[dim] = dimension_totals.get(dim, 0) + score
                dimension_counts[dim] = dimension_counts.get(dim, 0) + 1
        
        return {
            dim: dimension_totals[dim] / dimension_counts[dim]
            for dim in dimension_totals
        }
