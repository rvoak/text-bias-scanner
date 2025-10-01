"""Utility functions for text processing and bias detection."""

import re
import string
from typing import List, Dict, Any, Tuple
import unicodedata
from collections import Counter


def preprocess_text(text: str) -> str:
    """Preprocess text for bias detection.
    
    Args:
        text: Raw text to preprocess
        
    Returns:
        Preprocessed text
    """
    if not text:
        return ""
    
    # Normalize unicode characters
    text = unicodedata.normalize('NFKD', text)
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove non-printable characters but keep basic punctuation
    text = ''.join(char for char in text if char.isprintable() or char.isspace())
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks for processing.
    
    Args:
        text: Text to chunk
        chunk_size: Size of each chunk
        overlap: Overlap between chunks
        
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to end at a sentence boundary
        if end < len(text):
            last_period = chunk.rfind('.')
            last_exclamation = chunk.rfind('!')
            last_question = chunk.rfind('?')
            
            sentence_end = max(last_period, last_exclamation, last_question)
            if sentence_end > chunk_size * 0.7:  # Don't make chunks too small
                chunk = chunk[:sentence_end + 1]
                end = start + len(chunk)
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return chunks


def extract_keywords(text: str, min_length: int = 3) -> List[str]:
    """Extract keywords from text.
    
    Args:
        text: Text to extract keywords from
        min_length: Minimum length of keywords
        
    Returns:
        List of keywords
    """
    # Simple keyword extraction - remove punctuation and get unique words
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    words = text.split()
    keywords = [word for word in words if len(word) >= min_length]
    
    # Remove common stop words
    stop_words = {
        'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
        'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had',
        'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this',
        'that', 'these', 'those', 'they', 'them', 'their', 'there', 'where',
        'when', 'why', 'how', 'what', 'who', 'which'
    }
    
    keywords = [word for word in keywords if word not in stop_words]
    
    return list(set(keywords))  # Return unique keywords


def calculate_text_diversity(texts: List[str]) -> Dict[str, float]:
    """Calculate diversity metrics for a collection of texts.
    
    Args:
        texts: List of texts to analyze
        
    Returns:
        Dictionary with diversity metrics
    """
    if not texts:
        return {'vocabulary_diversity': 0.0, 'length_variance': 0.0}
    
    # Calculate vocabulary diversity
    all_words = []
    for text in texts:
        words = preprocess_text(text.lower()).split()
        all_words.extend(words)
    
    unique_words = len(set(all_words))
    total_words = len(all_words)
    vocab_diversity = unique_words / total_words if total_words > 0 else 0.0
    
    # Calculate length variance
    lengths = [len(text) for text in texts]
    if lengths:
        mean_length = sum(lengths) / len(lengths)
        variance = sum((length - mean_length) ** 2 for length in lengths) / len(lengths)
        length_variance = variance / mean_length if mean_length > 0 else 0.0
    else:
        length_variance = 0.0
    
    return {
        'vocabulary_diversity': vocab_diversity,
        'length_variance': length_variance,
        'total_texts': len(texts),
        'unique_words': unique_words,
        'total_words': total_words
    }


def normalize_score(score: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Normalize a score to a given range.
    
    Args:
        score: Score to normalize
        min_val: Minimum value of range
        max_val: Maximum value of range
        
    Returns:
        Normalized score
    """
    return max(min_val, min(max_val, score))


def get_confidence_level(score: float) -> str:
    """Get confidence level description for a bias score.
    
    Args:
        score: Bias confidence score (0-1)
        
    Returns:
        Confidence level description
    """
    if score >= 0.9:
        return "Very High"
    elif score >= 0.7:
        return "High"
    elif score >= 0.5:
        return "Medium"
    elif score >= 0.3:
        return "Low"
    else:
        return "Very Low"


def merge_overlapping_detections(detections: List[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
    """Merge overlapping bias detections.
    
    Args:
        detections: List of (start, end, confidence) tuples
        
    Returns:
        List of merged detections
    """
    if not detections:
        return []
    
    # Sort by start position
    detections.sort(key=lambda x: x[0])
    
    merged = [detections[0]]
    
    for current in detections[1:]:
        last_merged = merged[-1]
        
        # Check for overlap
        if current[0] <= last_merged[1]:
            # Merge by extending end position and taking max confidence
            new_end = max(last_merged[1], current[1])
            new_confidence = max(last_merged[2], current[2])
            merged[-1] = (last_merged[0], new_end, new_confidence)
        else:
            merged.append(current)
    
    return merged