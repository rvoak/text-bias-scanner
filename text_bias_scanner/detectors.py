"""Bias detection implementations for different types of bias."""

import re
from typing import List, Tuple, Dict, Set
from abc import ABC, abstractmethod


class BaseBiasDetector(ABC):
    """Abstract base class for bias detectors."""
    
    @abstractmethod
    def detect(self, text: str) -> Tuple[float, List[str], float]:
        """Detect bias in text.
        
        Returns:
            Tuple of (bias_score, flagged_terms, confidence)
        """
        pass


class GenderBiasDetector(BaseBiasDetector):
    """Detector for gender-based bias in text."""
    
    def __init__(self):
        self.male_terms = {
            'he', 'him', 'his', 'himself', 'man', 'men', 'male', 'boy', 'boys',
            'father', 'dad', 'son', 'brother', 'husband', 'boyfriend', 'uncle',
            'grandfather', 'guy', 'guys', 'dude', 'gentleman', 'sir'
        }
        self.female_terms = {
            'she', 'her', 'hers', 'herself', 'woman', 'women', 'female', 'girl', 'girls',
            'mother', 'mom', 'daughter', 'sister', 'wife', 'girlfriend', 'aunt',
            'grandmother', 'lady', 'ladies', 'madam', 'miss', 'mrs'
        }
        self.gendered_roles = {
            'nurse': 'female', 'teacher': 'female', 'secretary': 'female',
            'engineer': 'male', 'doctor': 'male', 'ceo': 'male', 'pilot': 'male'
        }
    
    def detect(self, text: str) -> Tuple[float, List[str], float]:
        """Detect gender bias in text."""
        if not text:
            return 0.0, [], 1.0
        
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        if not words:
            return 0.0, [], 1.0
        
        male_count = sum(1 for word in words if word in self.male_terms)
        female_count = sum(1 for word in words if word in self.female_terms)
        
        flagged_terms = []
        bias_indicators = 0
        
        # Check for gendered term imbalance
        total_gendered = male_count + female_count
        if total_gendered > 0:
            imbalance = abs(male_count - female_count) / total_gendered
            if imbalance > 0.6:  # Significant imbalance
                bias_indicators += 1
                flagged_terms.extend([w for w in words if w in self.male_terms or w in self.female_terms])
        
        # Check for stereotypical role associations
        for role, expected_gender in self.gendered_roles.items():
            if role in text_lower:
                context_words = self._get_context_words(text_lower, role)
                opposite_gender_terms = self.female_terms if expected_gender == 'male' else self.male_terms
                
                if any(term in context_words for term in opposite_gender_terms):
                    # Counter-stereotypical usage (good)
                    continue
                elif any(term in context_words for term in (self.male_terms if expected_gender == 'male' else self.female_terms)):
                    # Reinforces stereotype
                    bias_indicators += 0.5
                    flagged_terms.append(role)
        
        # Calculate bias score with proper normalization
        max_possible_bias = 2.0  # Theoretical maximum bias indicators
        bias_score = min(1.0, bias_indicators / max_possible_bias) if max_possible_bias > 0 else 0.0
        
        # Calculate confidence based on amount of gendered content
        confidence = min(1.0, total_gendered / len(words)) if words else 0.0
        
        return bias_score, list(set(flagged_terms)), confidence
    
    def _get_context_words(self, text: str, target_word: str, window_size: int = 5) -> Set[str]:
        """Get words in the context of a target word."""
        words = re.findall(r'\b\w+\b', text)
        context_words = set()
        
        for i, word in enumerate(words):
            if word == target_word:
                start = max(0, i - window_size)
                end = min(len(words), i + window_size + 1)
                context_words.update(words[start:end])
        
        return context_words


class RacialBiasDetector(BaseBiasDetector):
    """Detector for racial bias in text."""
    
    def __init__(self):
        self.racial_terms = {
            'black', 'white', 'asian', 'hispanic', 'latino', 'latina',
            'african', 'caucasian', 'european', 'american', 'native'
        }
        self.potentially_biased_patterns = [
            r'\b(all|most|many)\s+(black|white|asian|hispanic)\s+(people|men|women)\b',
            r'\b(typical|stereotypical)\s+(black|white|asian|hispanic)\b'
        ]
    
    def detect(self, text: str) -> Tuple[float, List[str], float]:
        """Detect racial bias in text."""
        if not text:
            return 0.0, [], 1.0
        
        text_lower = text.lower()
        flagged_terms = []
        bias_score = 0.0
        
        # Check for potentially biased patterns
        pattern_matches = 0
        for pattern in self.potentially_biased_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                pattern_matches += len(matches)
                flagged_terms.extend([' '.join(match) for match in matches])
        
        # Normalize bias score
        if pattern_matches > 0:
            bias_score = min(1.0, pattern_matches * 0.5)  # Each pattern match adds 0.5 to bias
        
        # Calculate confidence based on presence of racial terms
        racial_term_count = sum(1 for word in re.findall(r'\b\w+\b', text_lower) if word in self.racial_terms)
        total_words = len(re.findall(r'\b\w+\b', text_lower))
        confidence = min(1.0, racial_term_count / max(1, total_words))
        
        return bias_score, flagged_terms, confidence


class AgeBiasDetector(BaseBiasDetector):
    """Detector for age-based bias in text."""
    
    def __init__(self):
        self.age_terms = {
            'young', 'old', 'elderly', 'senior', 'youth', 'teenager', 'teen',
            'adult', 'child', 'kid', 'baby', 'infant', 'toddler', 'adolescent'
        }
        self.biased_age_patterns = [
            r'\b(too\s+)?(young|old)\s+(to|for)\b',
            r'\b(all|most)\s+(young|old|elderly)\s+people\b'
        ]
    
    def detect(self, text: str) -> Tuple[float, List[str], float]:
        """Detect age bias in text."""
        if not text:
            return 0.0, [], 1.0
        
        text_lower = text.lower()
        flagged_terms = []
        bias_score = 0.0
        
        # Check for biased age-related patterns
        pattern_matches = 0
        for pattern in self.biased_age_patterns:
            matches = re.findall(pattern, text_lower)
            if matches:
                pattern_matches += len(matches)
                flagged_terms.extend([' '.join(match) if isinstance(match, tuple) else match for match in matches])
        
        # Normalize bias score
        if pattern_matches > 0:
            bias_score = min(1.0, pattern_matches * 0.4)  # Each pattern match adds 0.4 to bias
        
        # Calculate confidence
        age_term_count = sum(1 for word in re.findall(r'\b\w+\b', text_lower) if word in self.age_terms)
        total_words = len(re.findall(r'\b\w+\b', text_lower))
        confidence = min(1.0, age_term_count / max(1, total_words))
        
        return bias_score, flagged_terms, confidence