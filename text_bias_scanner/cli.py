#!/usr/bin/env python3
"""
Command Line Interface for Text Bias Scanner.

Provides command-line access to bias detection, visualization,
and mitigation features.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

from .scanner import BiasScanner
from .types import BiasReport
from .visualizations import BiasVisualizer
from .mitigation import BiasMitigator
from .utils import load_text_data


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog='text-bias-scanner',
        description='Detect and analyze bias in text datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s scan dataset.txt --output report.json
  %(prog)s scan dataset.txt --visualize --output-dir ./results
  %(prog)s mitigate dataset.txt --strategy resample --output clean_dataset.txt
    """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Scan command
    scan_parser = subparsers.add_parser('scan', help='Scan text data for bias')
    scan_parser.add_argument('input', help='Input text file or directory')
    scan_parser.add_argument('--output', '-o', help='Output file for bias report (JSON)')
    scan_parser.add_argument('--format', choices=['json', 'csv', 'text'], 
                           default='json', help='Output format')
    scan_parser.add_argument('--threshold', type=float, default=0.7,
                           help='Bias detection threshold (0.0-1.0)')
    scan_parser.add_argument('--bias-types', nargs='+',
                           choices=['gender', 'racial', 'age', 'religious', 'socioeconomic'],
                           help='Specific bias types to detect')
    scan_parser.add_argument('--visualize', action='store_true',
                           help='Generate visualization dashboard')
    scan_parser.add_argument('--output-dir', help='Directory for visualization output')
    scan_parser.add_argument('--verbose', '-v', action='store_true',
                           help='Enable verbose output')
    
    # Mitigate command
    mitigate_parser = subparsers.add_parser('mitigate', help='Apply bias mitigation')
    mitigate_parser.add_argument('input', help='Input text file')
    mitigate_parser.add_argument('--output', '-o', required=True,
                               help='Output file for mitigated dataset')
    mitigate_parser.add_argument('--strategy', 
                               choices=['resample', 'augment', 'filter', 'reweight'],
                               default='resample', help='Mitigation strategy')
    mitigate_parser.add_argument('--target-balance', type=float, default=0.5,
                               help='Target balance ratio (0.0-1.0)')
    mitigate_parser.add_argument('--preserve-size', action='store_true',
                               help='Maintain original dataset size')
    mitigate_parser.add_argument('--verbose', '-v', action='store_true',
                               help='Enable verbose output')
    
    # Version command
    subparsers.add_parser('version', help='Show version information')
    
    return parser


def scan_command(args: argparse.Namespace) -> int:
    """Execute the scan command."""
    try:
        # Load input data
        if args.verbose:
            print(f"Loading data from {args.input}...")
        
        data = load_text_data(args.input)
        if not data:
            print("Error: No text data found in input", file=sys.stderr)
            return 1
        
        # Initialize scanner
        scanner = BiasScanner(threshold=args.threshold)
        
        # Scan for bias
        if args.verbose:
            print("Scanning for bias...")
        
        bias_types = args.bias_types or ['gender', 'racial', 'age', 'religious', 'socioeconomic']
        report = scanner.scan_dataset(data, bias_types=bias_types)
        
        # Generate output
        if args.output:
            output_path = Path(args.output)
            if args.format == 'json':
                with open(output_path, 'w') as f:
                    json.dump(report.to_dict(), f, indent=2)
            elif args.format == 'csv':
                report.to_csv(output_path)
            else:  # text format
                with open(output_path, 'w') as f:
                    f.write(report.to_text())
            
            if args.verbose:
                print(f"Report saved to {output_path}")
        else:
            # Print to stdout
            if args.format == 'json':
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(report.to_text())
        
        # Generate visualizations if requested
        if args.visualize:
            output_dir = Path(args.output_dir) if args.output_dir else Path('./bias_report')
            output_dir.mkdir(exist_ok=True)
            
            visualizer = BiasVisualizer()
            dashboard_path = visualizer.create_dashboard(report, output_dir)
            
            if args.verbose:
                print(f"Interactive dashboard created: {dashboard_path}")
        
        # Summary output
        if args.verbose:
            total_bias_score = sum(score for score in report.bias_scores.values())
            avg_bias_score = total_bias_score / len(report.bias_scores) if report.bias_scores else 0
            print(f"\nScan complete. Average bias score: {avg_bias_score:.3f}")
            print(f"High-risk items: {len([s for s in report.bias_scores.values() if s > args.threshold])}")
        
        return 0
        
    except Exception as e:
        print(f"Error during scanning: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def mitigate_command(args: argparse.Namespace) -> int:
    """Execute the mitigation command."""
    try:
        # Load input data
        if args.verbose:
            print(f"Loading data from {args.input}...")
        
        data = load_text_data(args.input)
        if not data:
            print("Error: No text data found in input", file=sys.stderr)
            return 1
        
        # Initialize mitigator
        mitigator = BiasMitigator()
        
        # Apply mitigation
        if args.verbose:
            print(f"Applying {args.strategy} mitigation strategy...")
        
        mitigated_data = mitigator.apply_mitigation(
            data,
            strategy=args.strategy,
            target_balance=args.target_balance,
            preserve_size=args.preserve_size
        )
        
        # Save results
        output_path = Path(args.output)
        if isinstance(mitigated_data, list):
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in mitigated_data:
                    f.write(f"{item}\n")
        else:
            mitigated_data.to_csv(output_path, index=False)
        
        if args.verbose:
            print(f"Mitigated dataset saved to {output_path}")
            print(f"Original size: {len(data)}, New size: {len(mitigated_data)}")
        
        return 0
        
    except Exception as e:
        print(f"Error during mitigation: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def version_command(args: argparse.Namespace) -> int:
    """Show version information."""
    from . import __version__
    print(f"text-bias-scanner {__version__}")
    return 0


def main() -> int:
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Route to appropriate command handler
    if args.command == 'scan':
        return scan_command(args)
    elif args.command == 'mitigate':
        return mitigate_command(args)
    elif args.command == 'version':
        return version_command(args)
    else:
        print(f"Unknown command: {args.command}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
