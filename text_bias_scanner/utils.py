"""Utility functions for text processing and bias analysis."""

import re
from typing import List, Dict, Set, Tuple
from collections import Counter


def tokenize_text(text: str, preserve_case: bool = False) -> List[str]:
    """Tokenize text into words, removing punctuation.
    
    Args:
        text: Input text to tokenize
        preserve_case: Whether to preserve original casing
        
    Returns:
        List of tokens
    """
    # Remove punctuation and split on whitespace
    cleaned = re.sub(r'[^\w\s]', ' ', text)
    tokens = cleaned.split()
    
    if not preserve_case:
        tokens = [token.lower() for token in tokens]
        
    return [token for token in tokens if token.strip()]


def extract_entities(text: str, entity_patterns: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Extract entities from text based on predefined patterns.
    
    Args:
        text: Input text
        entity_patterns: Dictionary mapping entity types to pattern lists
        
    Returns:
        Dictionary mapping entity types to found entities
    """
    entities = {}
    text_lower = text.lower()
    
    for entity_type, patterns in entity_patterns.items():
        found_entities = []
        for pattern in patterns:
            if isinstance(pattern, str):
                # Simple substring matching
                if pattern.lower() in text_lower:
                    found_entities.append(pattern)
            elif hasattr(pattern, 'findall'):
                # Regex pattern
                matches = pattern.findall(text)
                found_entities.extend(matches)
                
        entities[entity_type] = list(set(found_entities))
        
    return entities


def calculate_word_frequencies(texts: List[str]) -> Dict[str, float]:
    """Calculate normalized word frequencies across texts.
    
    Args:
        texts: List of text documents
        
    Returns:
        Dictionary mapping words to their normalized frequencies
    """
    all_tokens = []
    for text in texts:
        tokens = tokenize_text(text)
        all_tokens.extend(tokens)
        
    total_tokens = len(all_tokens)
    if total_tokens == 0:
        return {}
        
    word_counts = Counter(all_tokens)
    return {word: count / total_tokens for word, count in word_counts.items()}


def compute_bias_score(target_freq: float, baseline_freq: float, smoothing: float = 0.001) -> float:
    """Compute bias score comparing target frequency to baseline.
    
    Args:
        target_freq: Frequency in target group
        baseline_freq: Frequency in baseline group
        smoothing: Smoothing factor to avoid division by zero
        
    Returns:
        Bias score (positive indicates bias towards target)
    """
    if baseline_freq + smoothing == 0:
        return 0.0
        
    ratio = (target_freq + smoothing) / (baseline_freq + smoothing)
    # Convert to log scale and normalize
    import math
    return math.log(ratio)


def get_context_window(text: str, target_word: str, window_size: int = 5) -> List[str]:
    """Extract context words around target word.
    
    Args:
        text: Input text
        target_word: Word to find context for
        window_size: Number of words before/after target
        
    Returns:
        List of context words
    """
    tokens = tokenize_text(text)
    contexts = []
    
    for i, token in enumerate(tokens):
        if token.lower() == target_word.lower():
            start = max(0, i - window_size)
            end = min(len(tokens), i + window_size + 1)
            context = tokens[start:i] + tokens[i+1:end]
            contexts.extend(context)
            
    return contexts