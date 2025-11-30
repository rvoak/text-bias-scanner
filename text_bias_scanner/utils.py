"""Utility functions for text bias scanner.

This module provides common utility functions used across the bias scanner
components including text preprocessing, statistical calculations, and
data validation helpers.
"""

import re
import string
from typing import List, Dict, Any, Optional, Union
from collections import Counter
import numpy as np
from scipy import stats

from .exceptions import InvalidDatasetError


def preprocess_text(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = True,
    remove_extra_whitespace: bool = True
) -> str:
    """Preprocess text for bias analysis.
    
    Args:
        text: Input text to preprocess
        lowercase: Convert to lowercase
        remove_punctuation: Remove punctuation marks
        remove_extra_whitespace: Remove extra whitespace and newlines
        
    Returns:
        Preprocessed text string
    """
    if not isinstance(text, str):
        text = str(text)
    
    if lowercase:
        text = text.lower()
    
    if remove_punctuation:
        text = text.translate(str.maketrans('', '', string.punctuation))
    
    if remove_extra_whitespace:
        text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def tokenize_text(text: str) -> List[str]:
    """Simple tokenization for bias analysis.
    
    Args:
        text: Input text to tokenize
        
    Returns:
        List of tokens
    """
    return text.split()


def calculate_statistical_significance(
    group1: List[float],
    group2: List[float],
    alpha: float = 0.05
) -> Dict[str, Any]:
    """Calculate statistical significance between two groups.
    
    Args:
        group1: First group of values
        group2: Second group of values  
        alpha: Significance level
        
    Returns:
        Dictionary with statistical test results
    """
    if len(group1) == 0 or len(group2) == 0:
        return {
            'statistic': 0.0,
            'p_value': 1.0,
            'significant': False,
            'method': 'insufficient_data'
        }
    
    # Use t-test for comparing means
    statistic, p_value = stats.ttest_ind(group1, group2)
    
    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'significant': p_value < alpha,
        'method': 'welch_t_test',
        'alpha': alpha
    }


def calculate_effect_size(group1: List[float], group2: List[float]) -> float:
    """Calculate Cohen's d effect size between two groups.
    
    Args:
        group1: First group of values
        group2: Second group of values
        
    Returns:
        Cohen's d effect size
    """
    if len(group1) == 0 or len(group2) == 0:
        return 0.0
    
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return 0.0
    
    cohen_d = (mean1 - mean2) / pooled_std
    return abs(cohen_d)


def validate_dataset(
    data: Union[List[str], List[Dict[str, Any]]],
    required_keys: Optional[List[str]] = None
) -> None:
    """Validate dataset format and content.
    
    Args:
        data: Dataset to validate
        required_keys: Required keys for dictionary entries
        
    Raises:
        InvalidDatasetError: If dataset is invalid
    """
    if not isinstance(data, list) or len(data) == 0:
        raise InvalidDatasetError("Dataset must be a non-empty list")
    
    if isinstance(data[0], dict) and required_keys:
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise InvalidDatasetError(f"Item {i} is not a dictionary")
            
            missing_keys = set(required_keys) - set(item.keys())
            if missing_keys:
                raise InvalidDatasetError(
                    f"Item {i} missing required keys: {missing_keys}"
                )
    
    elif not all(isinstance(item, (str, dict)) for item in data):
        raise InvalidDatasetError("All items must be strings or dictionaries")


def calculate_diversity_metrics(texts: List[str]) -> Dict[str, float]:
    """Calculate text diversity metrics.
    
    Args:
        texts: List of text strings
        
    Returns:
        Dictionary of diversity metrics
    """
    if not texts:
        return {'vocabulary_size': 0, 'type_token_ratio': 0.0, 'unique_ratio': 0.0}
    
    # Combine all texts and tokenize
    all_tokens = []
    for text in texts:
        tokens = tokenize_text(preprocess_text(text))
        all_tokens.extend(tokens)
    
    if not all_tokens:
        return {'vocabulary_size': 0, 'type_token_ratio': 0.0, 'unique_ratio': 0.0}
    
    vocab_size = len(set(all_tokens))
    total_tokens = len(all_tokens)
    type_token_ratio = vocab_size / total_tokens if total_tokens > 0 else 0.0
    
    # Calculate text uniqueness
    unique_texts = len(set(texts))
    unique_ratio = unique_texts / len(texts)
    
    return {
        'vocabulary_size': vocab_size,
        'type_token_ratio': type_token_ratio,
        'unique_ratio': unique_ratio
    }


def safe_divide(numerator: float, denominator: float) -> float:
    """Safely divide two numbers, returning 0 if denominator is 0.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        
    Returns:
        Division result or 0.0 if denominator is 0
    """
    return numerator / denominator if denominator != 0 else 0.0


def normalize_scores(scores: List[float], method: str = 'minmax') -> List[float]:
    """Normalize a list of scores.
    
    Args:
        scores: List of scores to normalize
        method: Normalization method ('minmax' or 'zscore')
        
    Returns:
        Normalized scores
    """
    if not scores:
        return scores
    
    scores_array = np.array(scores)
    
    if method == 'minmax':
        min_val, max_val = scores_array.min(), scores_array.max()
        if max_val == min_val:
            return [0.5] * len(scores)  # All values are the same
        return ((scores_array - min_val) / (max_val - min_val)).tolist()
    
    elif method == 'zscore':
        mean_val, std_val = scores_array.mean(), scores_array.std()
        if std_val == 0:
            return [0.0] * len(scores)  # All values are the same
        return ((scores_array - mean_val) / std_val).tolist()
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def format_percentage(value: float, decimal_places: int = 1) -> str:
    """Format a decimal value as a percentage string.
    
    Args:
        value: Decimal value (0.0 to 1.0)
        decimal_places: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    percentage = value * 100
    return f"{percentage:.{decimal_places}f}%"
