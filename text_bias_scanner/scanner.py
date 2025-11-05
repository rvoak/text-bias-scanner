"""Main scanner module for text bias detection."""

from typing import List, Dict, Any, Optional
import numpy as np
from .types import BiasResult, BiasScore
from .detectors import GenderBiasDetector, RacialBiasDetector, AgeBiasDetector
from .bias_types import BiasType
from .metrics import calculate_bias_metrics


class TextBiasScanner:
    """Main class for scanning text datasets for potential biases."""
    
    def __init__(self, bias_types: Optional[List[BiasType]] = None):
        """Initialize the scanner with specified bias types to detect.
        
        Args:
            bias_types: List of bias types to detect. If None, detects all types.
        """
        self.bias_types = bias_types or list(BiasType)
        self.detectors = self._initialize_detectors()
    
    def _initialize_detectors(self) -> Dict[BiasType, Any]:
        """Initialize bias detectors based on specified bias types."""
        detectors = {}
        
        if BiasType.GENDER in self.bias_types:
            detectors[BiasType.GENDER] = GenderBiasDetector()
        if BiasType.RACIAL in self.bias_types:
            detectors[BiasType.RACIAL] = RacialBiasDetector()
        if BiasType.AGE in self.bias_types:
            detectors[BiasType.AGE] = AgeBiasDetector()
        
        return detectors
    
    def scan_text(self, text: str) -> BiasResult:
        """Scan a single text for biases.
        
        Args:
            text: Text to analyze for bias
            
        Returns:
            BiasResult containing detected biases and scores
        """
        if not text or not text.strip():
            return BiasResult(
                text=text,
                bias_scores={},
                overall_score=0.0,
                flagged_terms=[],
                confidence=1.0
            )
        
        bias_scores = {}
        all_flagged_terms = []
        confidence_scores = []
        
        for bias_type, detector in self.detectors.items():
            try:
                score, flagged_terms, confidence = detector.detect(text)
                # Ensure score is properly normalized between 0 and 1
                normalized_score = max(0.0, min(1.0, score))
                bias_scores[bias_type] = BiasScore(
                    value=normalized_score,
                    confidence=confidence,
                    flagged_terms=flagged_terms
                )
                all_flagged_terms.extend(flagged_terms)
                confidence_scores.append(confidence)
            except Exception as e:
                # Handle detector failures gracefully
                bias_scores[bias_type] = BiasScore(
                    value=0.0,
                    confidence=0.0,
                    flagged_terms=[]
                )
                print(f"Warning: {bias_type.value} detector failed: {str(e)}")
        
        # Calculate overall bias score with improved normalization
        overall_score = self._calculate_overall_score(bias_scores)
        overall_confidence = np.mean(confidence_scores) if confidence_scores else 0.0
        
        return BiasResult(
            text=text,
            bias_scores=bias_scores,
            overall_score=overall_score,
            flagged_terms=list(set(all_flagged_terms)),  # Remove duplicates
            confidence=overall_confidence
        )
    
    def scan_dataset(self, texts: List[str]) -> List[BiasResult]:
        """Scan multiple texts for biases.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            List of BiasResult objects
        """
        if not texts:
            return []
        
        return [self.scan_text(text) for text in texts]
    
    def _calculate_overall_score(self, bias_scores: Dict[BiasType, BiasScore]) -> float:
        """Calculate overall bias score from individual bias type scores.
        
        Args:
            bias_scores: Dictionary of bias scores by type
            
        Returns:
            Normalized overall bias score between 0 and 1
        """
        if not bias_scores:
            return 0.0
        
        # Use weighted average based on confidence scores
        weighted_sum = 0.0
        total_weight = 0.0
        
        for bias_score in bias_scores.values():
            if bias_score.confidence > 0:
                weight = bias_score.confidence
                weighted_sum += bias_score.value * weight
                total_weight += weight
        
        if total_weight == 0:
            return 0.0
        
        overall_score = weighted_sum / total_weight
        return max(0.0, min(1.0, overall_score))  # Ensure normalization
    
    def get_summary_statistics(self, results: List[BiasResult]) -> Dict[str, Any]:
        """Generate summary statistics for a batch of bias scan results.
        
        Args:
            results: List of BiasResult objects
            
        Returns:
            Dictionary containing summary statistics
        """
        if not results:
            return {
                'total_texts': 0,
                'avg_bias_score': 0.0,
                'high_bias_texts': 0,
                'bias_type_distribution': {},
                'most_common_flagged_terms': []
            }
        
        overall_scores = [r.overall_score for r in results]
        high_bias_threshold = 0.7
        
        # Count bias type occurrences
        bias_type_counts = {bias_type: 0 for bias_type in self.bias_types}
        all_flagged_terms = []
        
        for result in results:
            for bias_type, bias_score in result.bias_scores.items():
                if bias_score.value > 0.3:  # Significant bias threshold
                    bias_type_counts[bias_type] += 1
            all_flagged_terms.extend(result.flagged_terms)
        
        # Find most common flagged terms
        from collections import Counter
        term_counts = Counter(all_flagged_terms)
        most_common_terms = term_counts.most_common(10)
        
        return {
            'total_texts': len(results),
            'avg_bias_score': np.mean(overall_scores),
            'high_bias_texts': sum(1 for score in overall_scores if score > high_bias_threshold),
            'bias_type_distribution': bias_type_counts,
            'most_common_flagged_terms': most_common_terms
        }