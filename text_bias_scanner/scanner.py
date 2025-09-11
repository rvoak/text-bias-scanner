"""
Core bias detection functionality.
"""

import re
from typing import Dict, List, Optional, Union
from collections import defaultdict
import numpy as np
from .types import BiasResult, BiasCategory, BiasScore
from .detectors import (
    DemographicBiasDetector,
    CulturalBiasDetector,
    SentimentBiasDetector
)


class BiasScanner:
    """Main class for detecting biases in text data."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the bias scanner with optional configuration.
        
        Args:
            config: Optional configuration dictionary for bias detection
        """
        self.config = config or {}
        self.detectors = {
            BiasCategory.DEMOGRAPHIC: DemographicBiasDetector(),
            BiasCategory.CULTURAL: CulturalBiasDetector(),
            BiasCategory.SENTIMENT: SentimentBiasDetector()
        }
    
    def scan_text(self, text: str) -> BiasResult:
        """
        Scan a single text string for biases.
        
        Args:
            text: Input text to analyze
            
        Returns:
            BiasResult containing detected biases and scores
        """
        scores = {}
        flagged_passages = []
        suggestions = []
        
        # Run each detector
        for category, detector in self.detectors.items():
            result = detector.detect(text)
            scores[category] = result.score
            flagged_passages.extend(result.flagged_passages)
            suggestions.extend(result.suggestions)
        
        # Calculate overall bias score
        overall_score = np.mean(list(scores.values()))
        
        return BiasResult(
            overall_score=overall_score,
            category_scores=scores,
            flagged_passages=flagged_passages,
            suggestions=suggestions,
            text_length=len(text)
        )
    
    def scan_file(self, filepath: str, text_column: Optional[str] = None) -> List[BiasResult]:
        """
        Scan a file containing text data.
        
        Args:
            filepath: Path to the input file
            text_column: Column name if CSV file
            
        Returns:
            List of BiasResult objects
        """
        # Implementation would handle different file formats
        # For now, assume simple text file
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return [self.scan_text(text)]
    
    def generate_report(self, results: Union[BiasResult, List[BiasResult]], 
                      output_path: str) -> None:
        """
        Generate an HTML report from bias detection results.
        
        Args:
            results: BiasResult or list of BiasResults
            output_path: Path for output HTML file
        """
        from .dashboard import create_dashboard
        
        if isinstance(results, BiasResult):
            results = [results]
        
        create_dashboard(results, output_path)
