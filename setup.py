#!/usr/bin/env python3
"""
Setup script for text-bias-scanner package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
README_PATH = Path(__file__).parent / "README.md"
with open(README_PATH, "r", encoding="utf-8") as f:
    long_description = f.read()

# Read requirements
REQUIREMENTS_PATH = Path(__file__).parent / "requirements.txt"
with open(REQUIREMENTS_PATH, "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="text-bias-scanner",
    version="0.1.0",
    description="A lightweight tool to detect and flag potential biases in text datasets before model training",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Text Bias Scanner Team",
    author_email="contact@textbiasscanner.org",
    url="https://github.com/textbiasscanner/text-bias-scanner",
    packages=find_packages(),
    include_package_data=True,
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.10",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.910",
        ],
        "viz": [
            "plotly>=5.0",
            "dash>=2.0",
            "kaleido>=0.2",
        ],
    },
    entry_points={
        "console_scripts": [
            "text-bias-scanner=text_bias_scanner.cli:main",
            "bias-scan=text_bias_scanner.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Text Processing :: Linguistic",
    ],
    keywords=[
        "bias detection",
        "fairness",
        "nlp",
        "machine learning",
        "text analysis",
        "ethical ai",
        "dataset validation",
    ],
    python_requires=">=3.8",
    project_urls={
        "Bug Reports": "https://github.com/textbiasscanner/text-bias-scanner/issues",
        "Source": "https://github.com/textbiasscanner/text-bias-scanner",
        "Documentation": "https://text-bias-scanner.readthedocs.io/",
    },
)
