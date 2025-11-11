"""Command line interface for the text bias scanner."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from .scanner import TextBiasScanner
from .types import ScanConfig
from .exceptions import TextBiasScannerError


def setup_logging(verbose: bool = False) -> None:
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def load_texts_from_file(file_path: str) -> List[str]:
    """Load texts from a file.
    
    Args:
        file_path: Path to the input file
        
    Returns:
        List of text strings
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is unsupported
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    
    if path.suffix.lower() == '.json':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return [str(item) for item in data]
            elif isinstance(data, dict) and 'texts' in data:
                return [str(item) for item in data['texts']]
            else:
                raise ValueError("JSON file must contain a list or dict with 'texts' key")
    
    elif path.suffix.lower() == '.txt':
        with open(path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def save_report(report, output_path: str, format: str = 'json') -> None:
    """Save bias report to file.
    
    Args:
        report: BiasReport object
        output_path: Output file path
        format: Output format ('json' or 'txt')
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if format.lower() == 'json':
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
    
    elif format.lower() == 'txt':
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"Text Bias Scan Report\n")
            f.write(f"={'='*50}\n\n")
            f.write(f"Total texts analyzed: {report.total_texts}\n")
            f.write(f"Biases detected: {len(report.detected_biases)}\n\n")
            
            if report.detected_biases:
                f.write("Detected Biases:\n")
                f.write("-" * 20 + "\n")
                for bias in report.detected_biases:
                    f.write(f"Type: {bias.bias_type}\n")
                    f.write(f"Severity: {bias.severity}\n")
                    f.write(f"Description: {bias.description}\n")
                    f.write(f"Examples: {bias.examples[:3]}\n\n")
    
    print(f"Report saved to: {path}")


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser."""
    parser = argparse.ArgumentParser(
        description="Text Bias Scanner - Detect potential biases in text datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'input_file',
        help='Input file containing texts to analyze (JSON or TXT format)'
    )
    
    parser.add_argument(
        '-o', '--output',
        help='Output file path for the bias report',
        default='bias_report.json'
    )
    
    parser.add_argument(
        '-f', '--format',
        choices=['json', 'txt'],
        default='json',
        help='Output format for the report'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.7,
        help='Bias detection threshold (0.0-1.0)'
    )
    
    parser.add_argument(
        '--detectors',
        nargs='+',
        default=['gender', 'racial', 'age', 'religious'],
        help='Bias detectors to use'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='text-bias-scanner 0.1.0'
    )
    
    return parser


def main() -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    try:
        # Load input texts
        logger.info(f"Loading texts from: {args.input_file}")
        texts = load_texts_from_file(args.input_file)
        logger.info(f"Loaded {len(texts)} texts")
        
        # Configure scanner
        config = ScanConfig(
            threshold=args.threshold,
            enabled_detectors=args.detectors
        )
        
        # Run bias scan
        scanner = TextBiasScanner(config)
        logger.info("Starting bias analysis...")
        report = scanner.scan_texts(texts)
        
        # Save results
        save_report(report, args.output, args.format)
        
        # Print summary
        print(f"\nScan completed successfully!")
        print(f"Texts analyzed: {report.total_texts}")
        print(f"Biases detected: {len(report.detected_biases)}")
        
        if report.detected_biases:
            print(f"\nMost common bias types:")
            bias_counts = {}
            for bias in report.detected_biases:
                bias_counts[bias.bias_type] = bias_counts.get(bias.bias_type, 0) + 1
            
            for bias_type, count in sorted(bias_counts.items(), key=lambda x: x[1], reverse=True)[:3]:
                print(f"  {bias_type}: {count} instances")
        
        return 0
        
    except TextBiasScannerError as e:
        logger.error(f"Bias scanner error: {str(e)}")
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1
        
    except FileNotFoundError as e:
        logger.error(f"File error: {str(e)}")
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1
        
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        print(f"Unexpected error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
