"""Minimal `APIError` of the retired QDS server (the reference upscaler raises it).

The original module also carried FastAPI handlers; they are not needed for goldens.
"""

from __future__ import annotations


class APIError(Exception):
    """A domain error already shaped for the API."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.param = param
        self.code = code
