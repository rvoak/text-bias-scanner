# API Reference

## BiasScanner

Main class for detecting biases in text datasets.

### Constructor

```python
BiasScanner(config: BiasConfig = None, custom_detectors: List[CustomBiasDetector] = None)
```

**Parameters:**
- `config`: Configuration object for bias detection settings
- `custom_detectors`: List of custom bias detector implementations

### Methods

#### scan_dataset(data: List[str]) -> BiasResult

Scans a dataset for potential biases.

**Parameters:**
- `data`: List of text strings to analyze

**Returns:**
- `BiasResult`: Object containing bias scores and detailed analysis

#### scan_batches(data: Iterable[str], batch_size: int = 100) -> Iterator[BiasResult]

Processes large datasets in batches.

**Parameters:**
- `data`: Iterable of text strings
- `batch_size`: Number of items per batch

**Yields:**
- `BiasResult`: Result for each processed batch

## BiasConfig

Configuration class for bias detection parameters.

### Constructor

```python
BiasConfig(
    bias_types: List[BiasType] = None,
    threshold: float = 0.5,
    enable_mitigation: bool = False,
    language: str = 'en'
)
```

**Parameters:**
- `bias_types`: Types of biases to detect (default: all)
- `threshold`: Minimum score to flag as biased
- `enable_mitigation`: Whether to generate mitigation suggestions
- `language`: Language code for text analysis

## BiasResult

Container for bias detection results.

### Properties

- `overall_score: float` - Overall bias score (0-1)
- `bias_scores: Dict[BiasType, float]` - Scores by bias type
- `flagged_items: List[FlaggedItem]` - Items exceeding threshold
- `statistics: BiasStatistics` - Statistical summary
- `suggestions: List[MitigationSuggestion]` - Mitigation suggestions (if enabled)

### Methods

#### to_dict() -> Dict

Converts result to dictionary format.

#### to_csv(filepath: str)

Exports results to CSV file.

#### to_json(filepath: str)

Exports results to JSON file.

#### to_html(filepath: str)

Generates HTML report.

## BiasType

Enumeration of supported bias types.

```python
class BiasType(Enum):
    GENDER = "gender"
    RACIAL = "racial"
    AGE = "age"
    RELIGIOUS = "religious"
    SOCIOECONOMIC = "socioeconomic"
    CULTURAL = "cultural"
```

## Detectors

### GenderBiasDetector

Detects gender-based biases in text.

#### detect(text: str) -> float

Returns bias score for gender-related content.

### RacialBiasDetector

Detects racial and ethnic biases.

#### detect(text: str) -> float

Returns bias score for racial/ethnic content.

### AgeBiasDetector

Detects age-related biases.

#### detect(text: str) -> float

Returns bias score for age-related content.

### CustomBiasDetector

Base class for implementing custom bias detectors.

#### detect(text: str) -> float

**Abstract method** to be implemented by subclasses.

## Visualization

### create_dashboard(result: BiasResult) -> Dashboard

Creates interactive visualization dashboard.

**Parameters:**
- `result`: BiasResult object to visualize

**Returns:**
- `Dashboard`: Interactive dashboard object

### plot_bias_distribution(result: BiasResult) -> Figure

Generates bias score distribution plot.

### plot_bias_heatmap(result: BiasResult) -> Figure

Creates heatmap of bias types across dataset.

## Mitigation

### BiasMitigator

Provides bias mitigation suggestions.

#### get_suggestions(text: str) -> List[MitigationSuggestion]

Generates suggestions for reducing bias in text.

**Parameters:**
- `text`: Text to analyze for mitigation

**Returns:**
- List of `MitigationSuggestion` objects

### MitigationSuggestion

Container for mitigation recommendations.

**Properties:**
- `original: str` - Original biased text
- `alternative: str` - Suggested alternative
- `reason: str` - Explanation of why change is recommended
- `confidence: float` - Confidence score for suggestion

## Exceptions

### BiasDetectionError

Raised when bias detection fails.

### InvalidConfigError

Raised when configuration is invalid.

### UnsupportedLanguageError

Raised when specified language is not supported.