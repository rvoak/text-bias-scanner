"""Bias detection algorithms and implementations."""

import re
import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict, Counter
from functools import lru_cache

from .types import BiasResult, BiasType
from .bias_types import BIAS_PATTERNS, GENDERED_TERMS, RACIAL_TERMS
from .utils import preprocess_text, get_word_vectors


class BiasDetector:
    """Main bias detection engine with optimized algorithms."""
    
    def __init__(self, cache_size: int = 1000):
        self.cache_size = cache_size
        self._compiled_patterns = self._compile_patterns()
        self._term_frequencies = Counter()
        
    @lru_cache(maxsize=1000)
    def _compile_patterns(self) -> Dict[BiasType, List[re.Pattern]]:
        """Compile regex patterns once and cache them."""
        compiled = {}
        for bias_type, patterns in BIAS_PATTERNS.items():
            compiled[bias_type] = [
                re.compile(pattern, re.IGNORECASE | re.MULTILINE) 
                for pattern in patterns
            ]
        return compiled
    
    @lru_cache(maxsize=1000)
    def _get_cached_preprocessing(self, text: str) -> str:
        """Cache preprocessed text to avoid repeated computation."""
        return preprocess_text(text)
    
    def detect_bias(self, texts: List[str], batch_size: int = 100) -> List[BiasResult]:
        """Detect bias in texts with batched processing for memory efficiency."""
        results = []
        
        # Process in batches to manage memory
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = self._process_batch(batch)
            results.extend(batch_results)
            
        return results
    
    def _process_batch(self, texts: List[str]) -> List[BiasResult]:
        """Process a batch of texts efficiently."""
        results = []
        
        # Vectorized preprocessing
        preprocessed_texts = [self._get_cached_preprocessing(text) for text in texts]
        
        # Batch bias detection
        for i, (original_text, processed_text) in enumerate(zip(texts, preprocessed_texts)):
            bias_scores = self._calculate_bias_scores(processed_text)
            flagged_terms = self._extract_flagged_terms(processed_text)
            
            # Calculate overall confidence using optimized scoring
            confidence = self._calculate_confidence(bias_scores, flagged_terms)
            
            results.append(BiasResult(
                text=original_text,
                bias_scores=bias_scores,
                flagged_terms=flagged_terms,
                confidence=confidence,
                suggestions=self._generate_quick_suggestions(flagged_terms)
            ))
            
        return results
    
    def _calculate_bias_scores(self, text: str) -> Dict[BiasType, float]:
        """Calculate bias scores using optimized pattern matching."""
        scores = defaultdict(float)
        text_length = len(text.split())
        
        if text_length == 0:
            return dict(scores)
        
        # Use compiled patterns for faster matching
        for bias_type, patterns in self._compiled_patterns.items():
            matches = 0
            for pattern in patterns:
                matches += len(pattern.findall(text))
            
            # Normalize by text length
            scores[bias_type] = min(matches / text_length * 10, 1.0)
        
        return dict(scores)
    
    def _extract_flagged_terms(self, text: str) -> Dict[BiasType, Set[str]]:
        """Extract flagged terms using efficient set operations."""
        flagged = defaultdict(set)
        words = set(text.lower().split())
        
        # Use set intersection for faster lookup
        for term_type, terms in [(BiasType.GENDER, GENDERED_TERMS), 
                                (BiasType.RACIAL, RACIAL_TERMS)]:
            if isinstance(terms, (list, set)):
                flagged_words = words.intersection(set(terms))
                if flagged_words:
                    flagged[term_type] = flagged_words
        
        return dict(flagged)
    
    def _calculate_confidence(self, bias_scores: Dict[BiasType, float], 
                            flagged_terms: Dict[BiasType, Set[str]]) -> float:
        """Calculate confidence score using weighted metrics."""
        if not bias_scores and not flagged_terms:
            return 1.0
        
        # Weight bias scores and term counts
        score_weight = 0.7
        term_weight = 0.3
        
        max_bias_score = max(bias_scores.values()) if bias_scores else 0
        term_score = min(sum(len(terms) for terms in flagged_terms.values()) / 10, 1.0)
        
        weighted_score = (max_bias_score * score_weight) + (term_score * term_weight)
        return max(0.0, 1.0 - weighted_score)
    
    def _generate_quick_suggestions(self, flagged_terms: Dict[BiasType, Set[str]]) -> List[str]:
        """Generate quick suggestions for common bias patterns."""
        suggestions = []
        
        if BiasType.GENDER in flagged_terms:
            suggestions.append("Consider using gender-neutral language")
        
        if BiasType.RACIAL in flagged_terms:
            suggestions.append("Review racial terminology for potential bias")
        
        if len(flagged_terms) > 2:
            suggestions.append("Multiple bias types detected - comprehensive review recommended")
        
        return suggestions


class SemanticBiasDetector:
    """Semantic bias detection using word embeddings with memory optimization."""
    
    def __init__(self, embedding_dim: int = 100):
        self.embedding_dim = embedding_dim
        self._word_vectors = None
        self._loaded_vectors = set()
    
    def _lazy_load_vectors(self, words: Set[str]) -> Dict[str, np.ndarray]:
        """Lazy load only required word vectors to save memory."""
        if self._word_vectors is None:
            self._word_vectors = {}
        
        # Load only new words
        new_words = words - self._loaded_vectors
        if new_words:
            vectors = get_word_vectors(list(new_words), self.embedding_dim)
            self._word_vectors.update(vectors)
            self._loaded_vectors.update(new_words)
        
        return {word: self._word_vectors[word] for word in words 
                if word in self._word_vectors}
    
    def calculate_semantic_bias(self, text: str, 
                              bias_axis_words: Tuple[List[str], List[str]]) -> float:
        """Calculate semantic bias along specified axis with optimized computation."""
        words = preprocess_text(text).split()
        if not words:
            return 0.0
        
        # Get required vectors efficiently
        all_words = set(words + bias_axis_words[0] + bias_axis_words[1])
        vectors = self._lazy_load_vectors(all_words)
        
        if not vectors:
            return 0.0
        
        # Calculate bias axis using vectorized operations
        positive_vecs = [vectors[word] for word in bias_axis_words[0] if word in vectors]
        negative_vecs = [vectors[word] for word in bias_axis_words[1] if word in vectors]
        
        if not positive_vecs or not negative_vecs:
            return 0.0
        
        # Efficient bias calculation
        positive_center = np.mean(positive_vecs, axis=0)
        negative_center = np.mean(negative_vecs, axis=0)
        bias_direction = positive_center - negative_center
        bias_direction = bias_direction / np.linalg.norm(bias_direction)
        
        # Calculate text bias
        text_vecs = [vectors[word] for word in words if word in vectors]
        if not text_vecs:
            return 0.0
        
        text_center = np.mean(text_vecs, axis=0)
        bias_score = np.dot(text_center, bias_direction)
        
        # Normalize to [0, 1]
        return max(0, min(1, (bias_score + 1) / 2))