"""Custom exceptions for the text bias scanner."""


class TextBiasScannerError(Exception):
    """Base exception for text bias scanner errors."""
    pass


class InvalidInputError(TextBiasScannerError):
    """Raised when input data is invalid or malformed."""
    pass


class InsufficientDataError(TextBiasScannerError):
    """Raised when there's insufficient data for analysis."""
    pass


class BiasDetectionError(TextBiasScannerError):
    """Raised when bias detection fails."""
    pass


class VisualizationError(TextBiasScannerError):
    """Raised when visualization generation fails."""
    pass


class MitigationError(TextBiasScannerError):
    """Raised when bias mitigation fails."""
    pass


class ConfigurationError(TextBiasScannerError):
    """Raised when configuration is invalid."""
    pass
