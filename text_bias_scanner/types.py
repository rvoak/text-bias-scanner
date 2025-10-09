"""Type definitions for text bias scanner."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
from enum import Enum


class BiasType(Enum):
    """Enumeration of different bias types."""
    GENDER = "gender"
    RACIAL = "racial"
    AGE = "age"
    POLITICAL = "political"
    RELIGIOUS = "religious"
    SOCIOECONOMIC = "socioeconomic"
    SENTIMENT = "sentiment"
    CULTURAL = "cultural"


class SeverityLevel(Enum):
    """Bias severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DetectedBias:
    """Represents a detected bias instance."""
    bias_type: BiasType
    severity: SeverityLevel
    confidence: float
    text_span: tuple[int, int]  # start, end indices
    description: str
    suggestions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BiasResult:
    """Result of bias scanning operation."""
    text: str
    overall_score: float
    dimension_scores: Dict[str, float]
    detected_biases: List[DetectedBias]
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_severity_level(self) -> SeverityLevel:
        """Determine overall severity level based on score."""
        if self.overall_score >= 0.8:
            return SeverityLevel.CRITICAL
        elif self.overall_score >= 0.6:
            return SeverityLevel.HIGH
        elif self.overall_score >= 0.3:
            return SeverityLevel.MEDIUM
        else:
            return SeverityLevel.LOW
    
    def get_biases_by_type(self, bias_type: BiasType) -> List[DetectedBias]:
        """Get all detected biases of a specific type."""
        return [bias for bias in self.detected_biases if bias.bias_type == bias_type]


@dataclass
class ScanConfig:
    """Configuration for bias scanning."""
    enabled_detectors: Optional[List[str]] = None
    dimension_weights: Dict[str, float] = field(default_factory=lambda: {
        'gender': 1.0,
        'racial': 1.2,
        'age': 0.8,
        'political': 0.9,
        'sentiment': 0.7
    })
    high_bias_threshold: float = 0.6
    min_confidence_threshold: float = 0.5
    max_text_length: int = 10000
    preprocessing_enabled: bool = True
    case_sensitive: bool = False
    
    def validate(self) -> bool:
        """Validate configuration parameters."""
        if self.high_bias_threshold < 0 or self.high_bias_threshold > 1:
            return False
        if self.min_confidence_threshold < 0 or self.min_confidence_threshold > 1:
            return False
        if self.max_text_length <= 0:
            return False
        return True


@dataclass
class DetectorResult:
    """Result from a single bias detector."""
    detector_name: str
    score: float
    biases: List[DetectedBias]
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetSummary:
    """Summary statistics for a scanned dataset."""
    total_texts: int
    bias_distribution: Dict[BiasType, int]
    severity_distribution: Dict[SeverityLevel, int]
    average_scores: Dict[str, float]
    top_biased_texts: List[tuple[int, float]]  # index, score pairs
    recommendations: List[str] = field(default_factory=list)


# Type aliases for better readability
TextData = Union[str, List[str]]
BiasScores = Dict[str, float]
DetectorConfig = Dict[str, Any]
