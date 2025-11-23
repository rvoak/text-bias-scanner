# Text Bias Scanner

A lightweight tool to detect and flag potential biases in text datasets before model training.

## Features

- **Multi-dimensional bias scoring**: Comprehensive analysis across multiple bias dimensions including gender, racial, religious, and age-based biases
- **Interactive bias visualization dashboard**: Rich visualizations to explore bias patterns in your data
- **Automated bias mitigation suggestions**: Intelligent recommendations to reduce detected biases

## Installation

```bash
pip install text-bias-scanner
```

### Development Installation

```bash
git clone https://github.com/yourusername/text-bias-scanner.git
cd text-bias-scanner
pip install -e .
```

## Quick Start

```python
from text_bias_scanner import BiasScanner

# Initialize the scanner
scanner = BiasScanner()

# Analyze your text data
texts = [
    "The nurse helped the patient with her medication.",
    "The engineer fixed the problem quickly.",
    "The teacher graded the students' papers."
]

results = scanner.scan(texts)
print(f"Overall bias score: {results.overall_score}")

# View detailed bias breakdown
for bias_type, score in results.bias_scores.items():
    print(f"{bias_type}: {score}")
```

## Command Line Usage

```bash
# Scan a text file
text-bias-scanner scan input.txt --output results.json

# Generate visualization dashboard
text-bias-scanner visualize results.json --output dashboard.html

# Get mitigation suggestions
text-bias-scanner mitigate results.json --strategy balanced
```

## Advanced Usage

### Custom Bias Detection

```python
from text_bias_scanner import BiasScanner, BiasType
from text_bias_scanner.detectors import GenderBiasDetector, RacialBiasDetector

# Configure specific detectors
scanner = BiasScanner()
scanner.add_detector(GenderBiasDetector(sensitivity=0.8))
scanner.add_detector(RacialBiasDetector(include_implicit=True))

results = scanner.scan(texts, bias_types=[BiasType.GENDER, BiasType.RACIAL])
```

### Bias Mitigation

```python
from text_bias_scanner.mitigation import BiasMitigator, MitigationStrategy

mitigator = BiasMitigator()
suggestions = mitigator.suggest_mitigations(
    results, 
    strategy=MitigationStrategy.BALANCED
)

for suggestion in suggestions:
    print(f"Issue: {suggestion.issue}")
    print(f"Recommendation: {suggestion.recommendation}")
    print(f"Impact: {suggestion.expected_impact}")
```

### Visualization Dashboard

```python
from text_bias_scanner.visualizations import create_dashboard

# Create interactive dashboard
dashboard = create_dashboard(results)
dashboard.save("bias_analysis.html")

# Programmatic plotting
from text_bias_scanner.visualizations import plot_bias_distribution

fig = plot_bias_distribution(results)
fig.show()
```

## Supported Bias Types

- **Gender Bias**: Detects stereotypical associations with gender roles
- **Racial Bias**: Identifies racial stereotypes and implicit biases
- **Religious Bias**: Flags religious stereotyping and discrimination
- **Age Bias**: Detects ageism and age-related stereotypes
- **Socioeconomic Bias**: Identifies class-based biases and assumptions

## Configuration

Create a `bias_config.yaml` file to customize detection parameters:

```yaml
detectors:
  gender:
    sensitivity: 0.7
    include_pronouns: true
    stereotypes_only: false
  racial:
    include_implicit: true
    cultural_context: "US"
  religious:
    major_religions_only: false

scoring:
  aggregation_method: "weighted_average"
  severity_weights:
    high: 1.0
    medium: 0.6
    low: 0.3
```

## API Reference

See [docs/api_reference.md](docs/api_reference.md) for complete API documentation.

## Examples

Check out [docs/examples.md](docs/examples.md) for more detailed examples and use cases.

## Contributing

We welcome contributions! Please see our contributing guidelines for more information.

## License

MIT License - see LICENSE file for details.

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{text_bias_scanner,
  title={Text Bias Scanner: A Tool for Bias Detection in Text Datasets},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/text-bias-scanner}
}
```

## Support

For questions and support, please open an issue on GitHub or contact us at support@textbiasscanner.com.