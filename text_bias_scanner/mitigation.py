"""Bias mitigation suggestions and automated fixes."""

from typing import List, Dict, Tuple, Optional
import re
from .types import BiasResult, BiasCategory


class BiaseMitigationSuggestion:
    """Represents a suggestion for mitigating detected bias."""
    
    def __init__(self, original: str, suggested: str, reason: str, confidence: float):
        self.original = original
        self.suggested = suggested
        self.reason = reason
        self.confidence = confidence
    
    def to_dict(self) -> Dict[str, any]:
        return {
            "original": self.original,
            "suggested": self.suggested,
            "reason": self.reason,
            "confidence": self.confidence
        }


class BiasMitigator:
    """Provides automated suggestions for bias mitigation."""
    
    def __init__(self):
        # Gender-neutral alternatives
        self.gender_alternatives = {
            'he': 'they', 'she': 'they',
            'his': 'their', 'her': 'their', 'hers': 'theirs',
            'him': 'them', 'himself': 'themselves', 'herself': 'themselves',
            'man': 'person', 'woman': 'person',
            'men': 'people', 'women': 'people',
            'guys': 'people', 'dude': 'person',
            'chick': 'person', 'babe': 'person'
        }
        
        # More inclusive racial/ethnic alternatives
        self.racial_alternatives = {
            'minority': 'underrepresented group',
            'ethnic': 'cultural',
        }
        
        # Age-neutral alternatives
        self.age_alternatives = {
            'old': 'experienced',
            'elderly': 'older adults',
            'boomer': 'older generation',
            'millennial': 'younger generation'
        }
    
    def generate_suggestions(self, text: str, bias_results: List[BiasResult]) -> List[BiaseMitigationSuggestion]:
        """Generate mitigation suggestions based on bias detection results."""
        suggestions = []
        
        for result in bias_results:
            if result.score < 0.1:  # Skip low-confidence results
                continue
            
            category_suggestions = self._get_category_suggestions(
                text, result.category, result.flagged_terms
            )
            suggestions.extend(category_suggestions)
        
        # Remove duplicates and sort by confidence
        unique_suggestions = self._deduplicate_suggestions(suggestions)
        return sorted(unique_suggestions, key=lambda x: x.confidence, reverse=True)
    
    def _get_category_suggestions(self, text: str, category: BiasCategory, 
                                flagged_terms: List[str]) -> List[BiaseMitigationSuggestion]:
        """Get suggestions for a specific bias category."""
        suggestions = []
        
        if category == BiasCategory.GENDER:
            alternatives = self.gender_alternatives
            reason_template = "Replace gendered language with inclusive alternatives"
        elif category == BiasCategory.RACIAL:
            alternatives = self.racial_alternatives
            reason_template = "Use more inclusive terminology"
        elif category == BiasCategory.AGE:
            alternatives = self.age_alternatives
            reason_template = "Replace age-biased terms with neutral language"
        else:
            return suggestions
        
        for term in flagged_terms:
            if term.lower() in alternatives:
                suggestion = BiaseMitigationSuggestion(
                    original=term,
                    suggested=alternatives[term.lower()],
                    reason=reason_template,
                    confidence=0.8
                )
                suggestions.append(suggestion)
        
        return suggestions
    
    def _deduplicate_suggestions(self, suggestions: List[BiaseMitigationSuggestion]) -> List[BiaseMitigationSuggestion]:
        """Remove duplicate suggestions."""
        seen = set()
        unique_suggestions = []
        
        for suggestion in suggestions:
            key = (suggestion.original, suggestion.suggested)
            if key not in seen:
                seen.add(key)
                unique_suggestions.append(suggestion)
        
        return unique_suggestions
    
    def apply_suggestions(self, text: str, suggestions: List[BiaseMitigationSuggestion], 
                         auto_apply_threshold: float = 0.9) -> Tuple[str, List[str]]:
        """Apply mitigation suggestions to text."""
        modified_text = text
        applied_changes = []
        
        for suggestion in suggestions:
            if suggestion.confidence >= auto_apply_threshold:
                # Use word boundary regex to avoid partial replacements
                pattern = r'\b' + re.escape(suggestion.original) + r'\b'
                if re.search(pattern, modified_text, re.IGNORECASE):
                    modified_text = re.sub(
                        pattern, suggestion.suggested, modified_text, flags=re.IGNORECASE
                    )
                    applied_changes.append(
                        f"'{suggestion.original}' → '{suggestion.suggested}'"
                    )
        
        return modified_text, applied_changes
    
    def generate_mitigation_report(self, suggestions: List[BiaseMitigationSuggestion]) -> str:
        """Generate a human-readable mitigation report."""
        if not suggestions:
            return "No bias mitigation suggestions generated."
        
        report = "Bias Mitigation Suggestions:\n\n"
        
        for i, suggestion in enumerate(suggestions, 1):
            report += f"{i}. Replace '{suggestion.original}' with '{suggestion.suggested}'\n"
            report += f"   Reason: {suggestion.reason}\n"
            report += f"   Confidence: {suggestion.confidence:.2f}\n\n"
        
        return report