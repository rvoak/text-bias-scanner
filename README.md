# Text Bias Scanner

A lightweight tool to detect and flag potential biases in text datasets before model training.

## Features

- **Multi-dimensional bias scoring**: Detect various types of biases including gender, racial, age, and cultural biases
- **Interactive bias visualization dashboard**: Explore bias patterns through intuitive charts and graphs
- **Automated bias mitigation suggestions**: Get actionable recommendations to reduce detected biases

## Installation

```bash
pip install text-bias-scanner
```

## Quick Start

```python
from text_bias_scanner import BiasScanner

# Initialize scanner
scanner = BiasScanner()

# Scan your dataset
data = ["He is a great doctor", "She is a nurse"]
results = scanner.scan_dataset(data)

print(f"Overall bias score: {results.overall_score}")
print(f"Flagged items: {len(results.flagged_items)}")
```

## Supported Bias Types

- **Gender Bias**: Detects stereotypical gender associations
- **Racial Bias**: Identifies racial and ethnic prejudices
- **Age Bias**: Flags age-related discrimination
- **Religious Bias**: Detects religious stereotypes
- **Socioeconomic Bias**: Identifies class-based assumptions
- **Cultural Bias**: Flags cultural stereotypes and assumptions

## Visualization Dashboard

Create interactive dashboards to explore bias patterns:

```python
from text_bias_scanner.visualizations import create_dashboard

dashboard = create_dashboard(results)
dashboard.show()  # Opens in browser
```

## Configuration

Customize bias detection with configuration options:

```python
from text_bias_scanner import BiasScanner, BiasConfig
from text_bias_scanner.bias_types import BiasType

config = BiasConfig(
    bias_types=[BiasType.GENDER, BiasType.RACIAL],
    threshold=0.3,
    enable_mitigation=True
)

scanner = BiasScanner(config=config)
```

## Documentation

- [Usage Examples](docs/examples.md)
- [API Reference](docs/api_reference.md)
- [Contributing Guidelines](CONTRIBUTING.md)

## Requirements

- Python 3.7+
- NumPy
- Pandas
- Plotly (for visualizations)
- NLTK
- spaCy

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please read our contributing guidelines and submit pull requests.

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{text_bias_scanner,
  title={Text Bias Scanner: A Tool for Detecting Bias in Text Datasets},
  author={Text Bias Scanner Contributors},
  url={https://github.com/username/text-bias-scanner},
  year={2024}
}
```