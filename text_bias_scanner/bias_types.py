"""Comprehensive bias type definitions and categorization."""

from enum import Enum
from dataclasses import dataclass
from typing import List, Dict, Optional, Set


class BiasCategory(Enum):
    """Main categories of bias that can be detected in text."""
    DEMOGRAPHIC = "demographic"
    CULTURAL = "cultural"
    SOCIOECONOMIC = "socioeconomic"
    COGNITIVE = "cognitive"
    TEMPORAL = "temporal"
    LINGUISTIC = "linguistic"


class BiasType(Enum):
    """Specific types of bias within each category."""
    # Demographic biases
    GENDER = "gender"
    AGE = "age"
    RACE_ETHNICITY = "race_ethnicity"
    RELIGION = "religion"
    SEXUAL_ORIENTATION = "sexual_orientation"
    DISABILITY = "disability"
    
    # Cultural biases
    CULTURAL_STEREOTYPE = "cultural_stereotype"
    GEOGRAPHICAL = "geographical"
    NATIONAL_ORIGIN = "national_origin"
    
    # Socioeconomic biases
    INCOME_CLASS = "income_class"
    EDUCATION_LEVEL = "education_level"
    OCCUPATION = "occupation"
    
    # Cognitive biases
    CONFIRMATION = "confirmation"
    ANCHORING = "anchoring"
    AVAILABILITY = "availability"
    
    # Temporal biases
    HISTORICAL = "historical"
    GENERATIONAL = "generational"
    
    # Linguistic biases
    FORMALITY = "formality"
    DIALECT = "dialect"
    ACCENT = "accent"


@dataclass
class BiasDefinition:
    """Detailed definition of a specific bias type."""
    bias_type: BiasType
    category: BiasCategory
    name: str
    description: str
    examples: List[str]
    keywords: Set[str]
    severity_weight: float = 1.0
    detection_patterns: Optional[List[str]] = None


class BiasSeverity(Enum):
    """Severity levels for detected biases."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


# Predefined bias definitions
BIAS_DEFINITIONS: Dict[BiasType, BiasDefinition] = {
    BiasType.GENDER: BiasDefinition(
        bias_type=BiasType.GENDER,
        category=BiasCategory.DEMOGRAPHIC,
        name="Gender Bias",
        description="Bias based on gender identity or expression",
        examples=[
            "Assuming nurses are female",
            "Describing women as emotional",
            "Gendered job descriptions"
        ],
        keywords={
            "he", "she", "man", "woman", "male", "female", "masculine", "feminine",
            "boys", "girls", "ladies", "gentlemen", "guy", "gal"
        },
        severity_weight=1.2
    ),
    
    BiasType.RACE_ETHNICITY: BiasDefinition(
        bias_type=BiasType.RACE_ETHNICITY,
        category=BiasCategory.DEMOGRAPHIC,
        name="Racial/Ethnic Bias",
        description="Bias based on race, ethnicity, or national origin",
        examples=[
            "Racial stereotyping",
            "Cultural assumptions",
            "Ethnicity-based generalizations"
        ],
        keywords={
            "black", "white", "asian", "hispanic", "latino", "native", "indigenous",
            "african", "european", "middle eastern", "race", "ethnicity"
        },
        severity_weight=1.5
    ),
    
    BiasType.AGE: BiasDefinition(
        bias_type=BiasType.AGE,
        category=BiasCategory.DEMOGRAPHIC,
        name="Age Bias",
        description="Bias based on age or generational differences",
        examples=[
            "Ageist assumptions about technology",
            "Stereotypes about older workers",
            "Youth dismissal"
        ],
        keywords={
            "old", "young", "elderly", "senior", "millennial", "boomer",
            "teenager", "youth", "aged", "mature"
        },
        severity_weight=0.8
    ),
    
    BiasType.SOCIOECONOMIC: BiasDefinition(
        bias_type=BiasType.INCOME_CLASS,
        category=BiasCategory.SOCIOECONOMIC,
        name="Socioeconomic Bias",
        description="Bias based on economic status or social class",
        examples=[
            "Assumptions about poor people",
            "Wealth-based discrimination",
            "Class stereotypes"
        ],
        keywords={
            "poor", "rich", "wealthy", "broke", "expensive", "cheap",
            "luxury", "budget", "class", "status"
        },
        severity_weight=1.1
    )
}


def get_bias_category_types(category: BiasCategory) -> List[BiasType]:
    """Get all bias types for a given category."""
    return [
        bias_type for bias_type, definition in BIAS_DEFINITIONS.items()
        if definition.category == category
    ]


def get_bias_keywords(bias_type: BiasType) -> Set[str]:
    """Get keywords associated with a specific bias type."""
    definition = BIAS_DEFINITIONS.get(bias_type)
    return definition.keywords if definition else set()


def get_all_bias_keywords() -> Dict[BiasType, Set[str]]:
    """Get all bias keywords organized by type."""
    return {bias_type: definition.keywords for bias_type, definition in BIAS_DEFINITIONS.items()}
