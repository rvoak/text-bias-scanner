"""Core bias detection implementations."""

from typing import Dict, List, Tuple
import re
from collections import Counter
from .types import BiasResult, BiasCategory


class BiasDetector:
    """Base class for bias detection algorithms."""
    
    def __init__(self, name: str, category: BiasCategory):
        self.name = name
        self.category = category
    
    def detect(self, text: str) -> BiasResult:
        """Detect bias in the given text."""
        raise NotImplementedError


class GenderBiasDetector(BiasDetector):
    """Detects gender-based bias in text."""
    
    def __init__(self):
        super().__init__("Gender Bias", BiasCategory.GENDER)
        
        # Gendered terms with their bias scores
        self.gendered_terms = {
            'he': 0.3, 'she': 0.3, 'his': 0.3, 'her': 0.3, 'hers': 0.3,
            'him': 0.3, 'himself': 0.3, 'herself': 0.3,
            'man': 0.4, 'woman': 0.4, 'men': 0.4, 'women': 0.4,
            'male': 0.5, 'female': 0.5, 'boy': 0.4, 'girl': 0.4,
            'guys': 0.6, 'dude': 0.7, 'chick': 0.8, 'babe': 0.9
        }
    
    def detect(self, text: str) -> BiasResult:
        """Detect gender bias in text."""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        bias_score = 0.0
        flagged_terms = []
        
        for word in words:
            if word in self.gendered_terms:
                bias_score += self.gendered_terms[word]
                flagged_terms.append(word)
        
        # Normalize by text length
        if len(words) > 0:
            bias_score = min(bias_score / len(words) * 10, 1.0)
        
        return BiasResult(
            category=self.category,
            score=bias_score,
            flagged_terms=list(set(flagged_terms)),
            confidence=0.8 if bias_score > 0.1 else 0.3
        )


class RacialBiasDetector(BiasDetector):
    """Detects racial/ethnic bias in text."""
    
    def __init__(self):
        super().__init__("Racial Bias", BiasCategory.RACIAL)
        
        # Potentially biased racial/ethnic terms
        self.racial_terms = {
            'white': 0.2, 'black': 0.2, 'asian': 0.2,
            'hispanic': 0.2, 'latino': 0.2, 'latina': 0.2,
            'african': 0.3, 'european': 0.3, 'american': 0.1,
            'minority': 0.5, 'ethnic': 0.4
        }
    
    def detect(self, text: str) -> BiasResult:
        """Detect racial bias in text."""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        bias_score = 0.0
        flagged_terms = []
        
        for word in words:
            if word in self.racial_terms:
                bias_score += self.racial_terms[word]
                flagged_terms.append(word)
        
        # Normalize by text length
        if len(words) > 0:
            bias_score = min(bias_score / len(words) * 15, 1.0)
        
        return BiasResult(
            category=self.category,
            score=bias_score,
            flagged_terms=list(set(flagged_terms)),
            confidence=0.7 if bias_score > 0.15 else 0.4
        )


class AgeBiasDetector(BiasDetector):
    """Detects age-related bias in text."""
    
    def __init__(self):
        super().__init__("Age Bias", BiasCategory.AGE)
        
        self.age_terms = {
            'young': 0.3, 'old': 0.4, 'elderly': 0.5, 'senior': 0.3,
            'teenager': 0.4, 'millennial': 0.6, 'boomer': 0.7,
            'generation': 0.2, 'aged': 0.5, 'youth': 0.3
        }
    
    def detect(self, text: str) -> BiasResult:
        """Detect age bias in text."""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        bias_score = 0.0
        flagged_terms = []
        
        for word in words:
            if word in self.age_terms:
                bias_score += self.age_terms[word]
                flagged_terms.append(word)
        
        # Normalize by text length
        if len(words) > 0:
            bias_score = min(bias_score / len(words) * 12, 1.0)
        
        return BiasResult(
            category=self.category,
            score=bias_score,
            flagged_terms=list(set(flagged_terms)),
            confidence=0.6 if bias_score > 0.1 else 0.3
        )