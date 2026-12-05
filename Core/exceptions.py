"""Application-specific exception hierarchy."""


class AppError(Exception):
    """Base application exception with safe public message."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or message


class AuthenticationError(AppError):
    status_code = 401
    error_code = "authentication_failed"


class AuthorizationError(AppError):
    status_code = 403
    error_code = "forbidden"


class NotFoundError(AppError):
    status_code = 404
    error_code = "not_found"


class ConflictError(AppError):
    status_code = 409
    error_code = "conflict"


class ValidationError(AppError):
    status_code = 422
    error_code = "validation_error"


class PayloadTooLargeError(AppError):
    status_code = 413
    error_code = "payload_too_large"


class RateLimitExceededError(AppError):
    status_code = 429
    error_code = "rate_limit_exceeded"


class OllamaServiceError(AppError):
    status_code = 503
    error_code = "ollama_unavailable"


class OllamaModelNotFoundError(OllamaServiceError):
    status_code = 503
    error_code = "ollama_model_not_found"


class OllamaTimeoutError(OllamaServiceError):
    status_code = 504
    error_code = "ollama_timeout"


class DimensionMismatchError(AppError):
    status_code = 500
    error_code = "embedding_dimension_mismatch"


class IngestionError(AppError):
    status_code = 500
    error_code = "ingestion_failed"
