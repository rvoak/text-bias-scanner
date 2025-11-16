# Usage Examples

## Quick Start

```python
from text_bias_scanner import BiasScanner

# Initialize scanner
scanner = BiasScanner()

# Load your dataset
data = [
    "He is a great doctor",
    "She is a nurse",
    "The CEO announced new policies",
    "The secretary took notes"
]

# Scan for biases
results = scanner.scan_dataset(data)
print(f"Overall bias score: {results.overall_score}")
```

## Advanced Configuration

```python
from text_bias_scanner import BiasScanner, BiasConfig
from text_bias_scanner.bias_types import BiasType

# Custom configuration
config = BiasConfig(
    bias_types=[BiasType.GENDER, BiasType.RACIAL, BiasType.AGE],
    threshold=0.3,
    enable_mitigation=True
)

scanner = BiasScanner(config=config)
results = scanner.scan_dataset(data)
```

## Visualization Dashboard

```python
from text_bias_scanner.visualizations import create_dashboard

# Create interactive dashboard
dashboard = create_dashboard(results)
dashboard.show()  # Opens in browser
```

## Batch Processing

```python
import pandas as pd
from text_bias_scanner import BiasScanner

# Load large dataset
df = pd.read_csv('large_dataset.csv')
scanner = BiasScanner()

# Process in batches
for batch in scanner.scan_batches(df['text'], batch_size=1000):
    print(f"Processed batch with score: {batch.overall_score}")
```

## Custom Bias Detection

```python
from text_bias_scanner.detectors import CustomBiasDetector

class DomainSpecificDetector(CustomBiasDetector):
    def __init__(self):
        super().__init__()
        self.bias_terms = {
            'technical': ['rockstar', 'ninja', 'guru'],
            'exclusionary': ['culture fit', 'team player']
        }
    
    def detect(self, text: str) -> float:
        # Custom detection logic
        score = 0.0
        for category, terms in self.bias_terms.items():
            for term in terms:
                if term.lower() in text.lower():
                    score += 0.2
        return min(score, 1.0)

# Use custom detector
scanner = BiasScanner(custom_detectors=[DomainSpecificDetector()])
```

## Bias Mitigation

```python
from text_bias_scanner.mitigation import BiasMitigator

mitigator = BiasMitigator()

# Get suggestions for biased text
biased_text = "He is a strong leader while she is emotional"
suggestions = mitigator.get_suggestions(biased_text)

for suggestion in suggestions:
    print(f"Original: {suggestion.original}")
    print(f"Suggested: {suggestion.alternative}")
    print(f"Reason: {suggestion.reason}")
```

## Export Results

```python
# Export to various formats
results.to_csv('bias_report.csv')
results.to_json('bias_report.json')
results.to_html('bias_report.html')
```