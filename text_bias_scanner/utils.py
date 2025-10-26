"""Utility functions and helpers with performance optimizations."""

import re
import string
import numpy as np
from typing import Dict, List, Optional, Set, Union
from functools import lru_cache
from collections import defaultdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Compile regex patterns once at module level
NON_ALPHA_PATTERN = re.compile(r'[^a-zA-Z\s]')
WHITESPACE_PATTERN = re.compile(r'\s+')
URL_PATTERN = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')

# Precompile stopwords set for faster lookup
STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
    'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'between', 'among', 'throughout', 'instead', 'however',
    'although', 'though', 'because', 'since', 'while', 'when', 'where', 'how',
    'what', 'which', 'who', 'whom', 'whose', 'why', 'this', 'that', 'these', 'those',
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
    'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her',
    'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs',
    'themselves', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have',
    'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'will', 'would', 'should',
    'could', 'can', 'may', 'might', 'must', 'shall'
}


@lru_cache(maxsize=10000)
def preprocess_text(text: str, remove_stopwords: bool = True, 
                  min_word_length: int = 2) -> str:
    """Preprocess text with caching for repeated calls.
    
    Args:
        text: Input text to preprocess
        remove_stopwords: Whether to remove common stopwords
        min_word_length: Minimum word length to keep
    
    Returns:
        Preprocessed text string
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower().strip()
    
    # Remove URLs and emails first
    text = URL_PATTERN.sub('', text)
    text = EMAIL_PATTERN.sub('', text)
    
    # Remove punctuation and non-alphabetic characters
    text = NON_ALPHA_PATTERN.sub(' ', text)
    
    # Normalize whitespace
    text = WHITESPACE_PATTERN.sub(' ', text)
    
    if remove_stopwords or min_word_length > 1:
        words = text.split()
        filtered_words = []
        
        for word in words:
            # Check word length
            if len(word) < min_word_length:
                continue
            
            # Check stopwords
            if remove_stopwords and word in STOPWORDS:
                continue
            
            filtered_words.append(word)
        
        text = ' '.join(filtered_words)
    
    return text.strip()


def batch_preprocess_texts(texts: List[str], batch_size: int = 1000,
                          **kwargs) -> List[str]:
    """Batch preprocess texts for memory efficiency.
    
    Args:
        texts: List of texts to preprocess
        batch_size: Size of processing batches
        **kwargs: Arguments passed to preprocess_text
    
    Returns:
        List of preprocessed texts
    """
    processed_texts = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_processed = [preprocess_text(text, **kwargs) for text in batch]
        processed_texts.extend(batch_processed)
        
        # Log progress for large batches
        if len(texts) > 10000 and i % 10000 == 0:
            logger.info(f"Processed {i + len(batch)}/{len(texts)} texts")
    
    return processed_texts


@lru_cache(maxsize=100)
def get_word_vectors(words: Union[List[str], tuple], 
                    embedding_dim: int = 100) -> Dict[str, np.ndarray]:
    """Get word embeddings with caching.
    
    Args:
        words: Words to get embeddings for (tuple for caching)
        embedding_dim: Dimension of embeddings
    
    Returns:
        Dictionary mapping words to their embeddings
    """
    if isinstance(words, list):
        words = tuple(words)  # Convert to tuple for caching
    
    # Generate random embeddings for demo (replace with real embeddings)
    np.random.seed(42)  # For reproducibility
    vectors = {}
    
    for i, word in enumerate(words):
        # Use word hash as seed for consistent vectors
        np.random.seed(hash(word) % 2**32)
        vectors[word] = np.random.randn(embedding_dim).astype(np.float32)
        # Normalize vector
        vectors[word] = vectors[word] / np.linalg.norm(vectors[word])
    
    return vectors


def calculate_text_statistics(texts: List[str]) -> Dict[str, Union[float, int]]:
    """Calculate text statistics efficiently.
    
    Args:
        texts: List of texts to analyze
    
    Returns:
        Dictionary of text statistics
    """
    if not texts:
        return {}
    
    # Use numpy for efficient calculations
    word_counts = [len(text.split()) for text in texts if text]
    char_counts = [len(text) for text in texts if text]
    
    if not word_counts:
        return {}
    
    word_counts_array = np.array(word_counts)
    char_counts_array = np.array(char_counts)
    
    return {
        'total_texts': len(texts),
        'avg_words_per_text': float(np.mean(word_counts_array)),
        'median_words_per_text': float(np.median(word_counts_array)),
        'std_words_per_text': float(np.std(word_counts_array)),
        'avg_chars_per_text': float(np.mean(char_counts_array)),
        'median_chars_per_text': float(np.median(char_counts_array)),
        'min_words': int(np.min(word_counts_array)),
        'max_words': int(np.max(word_counts_array)),
        'total_words': int(np.sum(word_counts_array))
    }


def extract_ngrams(text: str, n: int = 2, min_frequency: int = 1) -> Dict[str, int]:
    """Extract n-grams from text efficiently.
    
    Args:
        text: Input text
        n: N-gram size
        min_frequency: Minimum frequency to include n-gram
    
    Returns:
        Dictionary of n-grams and their frequencies
    """
    if not text or n < 1:
        return {}
    
    words = preprocess_text(text).split()
    if len(words) < n:
        return {}
    
    ngrams = defaultdict(int)
    
    # Generate n-grams efficiently
    for i in range(len(words) - n + 1):
        ngram = ' '.join(words[i:i + n])
        ngrams[ngram] += 1
    
    # Filter by minimum frequency
    return {ngram: count for ngram, count in ngrams.items() 
            if count >= min_frequency}


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value to return if division by zero
    
    Returns:
        Division result or default value
    """
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except (TypeError, ValueError):
        return default


def normalize_scores(scores: Dict[str, float], 
                    method: str = 'minmax') -> Dict[str, float]:
    """Normalize scores using specified method.
    
    Args:
        scores: Dictionary of scores to normalize
        method: Normalization method ('minmax', 'zscore', 'unit')
    
    Returns:
        Dictionary of normalized scores
    """
    if not scores:
        return scores
    
    values = list(scores.values())
    if not values:
        return scores
    
    values_array = np.array(values)
    
    if method == 'minmax':
        min_val, max_val = np.min(values_array), np.max(values_array)
        if max_val == min_val:
            normalized = np.ones_like(values_array)
        else:
            normalized = (values_array - min_val) / (max_val - min_val)
    
    elif method == 'zscore':
        mean_val, std_val = np.mean(values_array), np.std(values_array)
        if std_val == 0:
            normalized = np.zeros_like(values_array)
        else:
            normalized = (values_array - mean_val) / std_val
    
    elif method == 'unit':
        norm = np.linalg.norm(values_array)
        if norm == 0:
            normalized = np.zeros_like(values_array)
        else:
            normalized = values_array / norm
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return {key: float(normalized[i]) for i, key in enumerate(scores.keys())}