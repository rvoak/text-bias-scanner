"""Core type definitions for the text bias scanner."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union
from enum import Enum

from .bias_types import BiasType, BiasCategory, BiasSeverity


@dataclass
class TextSpan:
    """Represents a span of text with location information."""
    text: str
    start: int
    end: int
    line_number: Optional[int] = None


@dataclass
class BiasDetection:
    """Represents a detected bias instance."""
    bias_type: BiasType
    severity: BiasSeverity
    confidence: float
    text_span: TextSpan
    context: str
    explanation: str
    suggestions: List[str]
    metadata: Dict[str, Any]


@dataclass
class BiasScore:
    """Aggregate bias score for a text or dataset."""
    overall_score: float
    category_scores: Dict[BiasCategory, float]
    type_scores: Dict[BiasType, float]
    detection_count: int
    severity_distribution: Dict[BiasSeverity, int]


@dataclass
class ScanResult:
    """Complete result of a bias scan operation."""
    text_id: str
    original_text: str
    detections: List[BiasDetection]
    bias_score: BiasScore
    scan_metadata: Dict[str, Any]
    timestamp: str


@dataclass
class DatasetScanResult:
    """Result of scanning an entire dataset."""
    dataset_name: str
    total_texts: int
    scan_results: List[ScanResult]
    aggregate_score: BiasScore
    summary_statistics: Dict[str, Any]
    scan_config: Dict[str, Any]


class ScanConfig:
    """Configuration for bias scanning operations."""
    
    def __init__(
        self,
        enabled_bias_types: Optional[List[BiasType]] = None,
        severity_threshold: BiasSeverity = BiasSeverity.LOW,
        confidence_threshold: float = 0.5,
        context_window: int = 100,
        include_suggestions: bool = True,
        custom_keywords: Optional[Dict[BiasType, List[str]]] = None
    ):
        self.enabled_bias_types = enabled_bias_types or list(BiasType)
        self.severity_threshold = severity_threshold
        self.confidence_threshold = confidence_threshold
        self.context_window = context_window
        self.include_suggestions = include_suggestions
        self.custom_keywords = custom_keywords or {}


@dataclass
class MitigationSuggestion:
    """Represents a suggested mitigation for detected bias."""
    bias_detection: BiasDetection
    suggestion_type: str
    original_text: str
    suggested_text: str
    explanation: str
    confidence: float
    impact_score: float
