"""Custom exception hierarchy for Prism."""


class PrismError(Exception):
    """Base exception for all Prism errors."""


# --- Data Source Errors ---

class DataSourceError(PrismError):
    """Base error for data source failures."""

    def __init__(self, message: str, source_name: str = "", is_retryable: bool = False):
        super().__init__(message)
        self.source_name = source_name
        self.is_retryable = is_retryable


class DataSourceUnavailableError(DataSourceError):
    """Data source is unreachable or timed out."""

    def __init__(self, message: str, source_name: str = ""):
        super().__init__(message, source_name=source_name, is_retryable=True)


class DataSourceRateLimitError(DataSourceError):
    """API rate limit exceeded."""

    def __init__(self, message: str, source_name: str = ""):
        super().__init__(message, source_name=source_name, is_retryable=True)


class DataSourceAuthError(DataSourceError):
    """Invalid or missing API key."""

    def __init__(self, message: str, source_name: str = ""):
        super().__init__(message, source_name=source_name, is_retryable=False)


# --- ML Errors ---

class MLModelError(PrismError):
    """Base error for ML model failures."""


class ModelNotTrainedError(MLModelError):
    """Model has not been trained yet."""


class InsufficientDataError(MLModelError):
    """Not enough data to train or predict."""


# --- Agent Errors ---

class AgentError(PrismError):
    """Error in Claude AI agent."""


# --- Pipeline Errors ---

class PipelineError(PrismError):
    """Error in pipeline orchestration."""


class TickerResolutionError(PipelineError):
    """Could not resolve company name to ticker symbol."""


# --- Config Errors ---

class ConfigurationError(PrismError):
    """Invalid or missing configuration."""


# --- Report Errors ---

class ReportGenerationError(PrismError):
    """Error generating report output."""
