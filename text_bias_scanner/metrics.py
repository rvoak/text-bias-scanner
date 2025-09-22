"""Bias metrics and statistical measures."""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import statistics


class BiasLevel(Enum):
    """Enumeration of bias severity levels."""
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class BiasMetric:
    """Container for bias measurement results."""
    name: str
    score: float
    level: BiasLevel
    description: str
    confidence: float = 0.0
    
    def __post_init__(self):
        """Validate metric values after initialization."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1")
            
    def to_dict(self) -> Dict:
        """Convert metric to dictionary representation."""
        return {
            'name': self.name,
            'score': self.score,
            'level': self.level.value,
            'description': self.description,
            'confidence': self.confidence
        }


def determine_bias_level(score: float, thresholds: Optional[Dict[str, float]] = None) -> BiasLevel:
    """Determine bias level based on score and thresholds.
    
    Args:
        score: Bias score (typically absolute value)
        thresholds: Custom thresholds for bias levels
        
    Returns:
        BiasLevel enum value
    """
    if thresholds is None:
        thresholds = {
            'critical': 2.0,
            'high': 1.0,
            'moderate': 0.5,
            'low': 0.0
        }
    
    abs_score = abs(score)
    
    if abs_score >= thresholds['critical']:
        return BiasLevel.CRITICAL
    elif abs_score >= thresholds['high']:
        return BiasLevel.HIGH
    elif abs_score >= thresholds['moderate']:
        return BiasLevel.MODERATE
    else:
        return BiasLevel.LOW


def calculate_statistical_parity(group_a_rate: float, group_b_rate: float) -> float:
    """Calculate statistical parity difference between two groups.
    
    Args:
        group_a_rate: Rate for group A (e.g., positive outcome rate)
        group_b_rate: Rate for group B
        
    Returns:
        Statistical parity difference (0 = perfect parity)
    """
    return abs(group_a_rate - group_b_rate)


def calculate_representation_bias(group_counts: Dict[str, int]) -> Dict[str, float]:
    """Calculate representation bias across different groups.
    
    Args:
        group_counts: Dictionary mapping group names to counts
        
    Returns:
        Dictionary mapping groups to representation bias scores
    """
    total_count = sum(group_counts.values())
    if total_count == 0:
        return {group: 0.0 for group in group_counts}
    
    expected_rate = 1.0 / len(group_counts)  # Uniform distribution
    bias_scores = {}
    
    for group, count in group_counts.items():
        actual_rate = count / total_count
        # Bias as deviation from uniform distribution
        bias_scores[group] = abs(actual_rate - expected_rate) / expected_rate
        
    return bias_scores


def calculate_sentiment_bias(group_sentiments: Dict[str, List[float]]) -> Dict[str, float]:
    """Calculate sentiment bias between groups.
    
    Args:
        group_sentiments: Dictionary mapping groups to sentiment score lists
        
    Returns:
        Dictionary mapping groups to sentiment bias scores
    """
    if not group_sentiments:
        return {}
    
    # Calculate mean sentiment for each group
    group_means = {}
    for group, sentiments in group_sentiments.items():
        if sentiments:
            group_means[group] = statistics.mean(sentiments)
        else:
            group_means[group] = 0.0
    
    # Calculate overall mean
    overall_mean = statistics.mean(group_means.values())
    
    # Bias as deviation from overall mean
    bias_scores = {}
    for group, mean_sentiment in group_means.items():
        bias_scores[group] = abs(mean_sentiment - overall_mean)
        
    return bias_scores


def aggregate_bias_metrics(metrics: List[BiasMetric]) -> Dict[str, float]:
    """Aggregate multiple bias metrics into summary statistics.
    
    Args:
        metrics: List of BiasMetric objects
        
    Returns:
        Dictionary with aggregated statistics
    """
    if not metrics:
        return {'overall_score': 0.0, 'max_score': 0.0, 'avg_score': 0.0}
    
    scores = [abs(metric.score) for metric in metrics]
    confidences = [metric.confidence for metric in metrics]
    
    # Weight scores by confidence
    weighted_scores = [score * conf for score, conf in zip(scores, confidences)]
    total_confidence = sum(confidences)
    
    if total_confidence > 0:
        weighted_avg = sum(weighted_scores) / total_confidence
    else:
        weighted_avg = statistics.mean(scores)
    
    return {
        'overall_score': weighted_avg,
        'max_score': max(scores),
        'avg_score': statistics.mean(scores),
        'metric_count': len(metrics)
    }