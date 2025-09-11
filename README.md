# Text Bias Scanner

A lightweight tool to detect and flag potential biases in text datasets before model training. Identifies demographic, cultural, and sentiment biases in training data to improve ML model fairness.

## Features

- Multi-dimensional bias scoring across demographic, cultural, and sentiment dimensions
- Interactive bias visualization dashboard
- Automated bias mitigation suggestions

## Installation

```bash
pip install -r requirements.txt
```

For development:
```bash
pip install -e .
```

## Usage

### Basic bias scanning
```python
from text_bias_scanner import BiasScanner

scanner = BiasScanner()
results = scanner.scan_text("Your text data here")
print(results.summary())
```

### Batch processing
```python
scanner = BiasScanner()
results = scanner.scan_file("path/to/dataset.csv")
scanner.generate_report(results, "bias_report.html")
```

### Command line interface
```bash
# Scan a single file
python -m text_bias_scanner scan dataset.txt

# Generate interactive dashboard
python -m text_bias_scanner dashboard dataset.csv --output report.html

# Get mitigation suggestions
python -m text_bias_scanner suggest dataset.csv --bias-type demographic
```

## Output

The scanner provides:
- Bias scores (0-1) across multiple dimensions
- Detailed bias breakdown by category
- Flagged problematic passages with explanations
- Actionable mitigation recommendations

## License

MIT License