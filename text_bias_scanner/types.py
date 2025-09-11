"""
Type definitions for the bias scanner.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional


class BiasCategory(Enum):
    """Categories of bias that can be detected."""
    DEMOGRAPHIC = "demographic"
    CULTURAL = "cultural"
    SENTIMENT = "sentiment"


@dataclass
class BiasScore:
    """Represents a bias score with confidence and explanation."""
    score: float  # 0.0 to 1.0, where 1.0 is most biased
    confidence: float  # 0.0 to 1.0
    explanation: str


@dataclass
class FlaggedPassage:
    """A passage of text flagged as potentially biased."""
    text: str
    start_pos: int
    end_pos: int
    category: BiasCategory
    severity: float  # 0.0 to 1.0
    explanation: str


@dataclass
class MitigationSuggestion:
    """A suggestion for mitigating detected bias."""
    category: BiasCategory
    suggestion: str
    priority: str  # "high", "medium", "low"
    example: Optional[str] = None


@dataclass
class DetectionResult:
    """Result from a single bias detector."""
    score: float
    flagged_passages: List[FlaggedPassage]
    suggestions: List[MitigationSuggestion]


@dataclass
class BiasResult:
    """Complete bias analysis result for a text."""
    overall_score: float
    category_scores: Dict[BiasCategory, float]
    flagged_passages: List[FlaggedPassage]
    suggestions: List[MitigationSuggestion]
    text_length: int
    
    def summary(self) -> str:
        """Return a text summary of the bias analysis."""
        lines = [
            f"Bias Analysis Summary",
            f"Overall Bias Score: {self.overall_score:.3f}",
            f"Text Length: {self.text_length} characters",
            f"Flagged Passages: {len(self.flagged_passages)}",
            "",
            "Category Scores:"
        ]
        
        for category, score in self.category_scores.items():
            lines.append(f"  {category.value.title()}: {score:.3f}")
        
        if self.flagged_passages:
            lines.extend(["", "Top Issues:"])
            for passage in sorted(self.flagged_passages, 
                                key=lambda x: x.severity, reverse=True)[:3]:
                lines.append(f"  - {passage.explanation}")
        
        return "\n".join(lines)
