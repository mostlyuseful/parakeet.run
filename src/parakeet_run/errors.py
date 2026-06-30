"""User-facing application errors."""

from __future__ import annotations


class ParakeetRunError(Exception):
    """Base class for expected user-facing errors."""


class AudioInputError(ParakeetRunError):
    """Audio file could not be read or validated."""


class ModelInputError(ParakeetRunError):
    """Model path or model files are invalid."""


class ProviderInputError(ParakeetRunError):
    """Requested execution provider is unavailable or unsupported."""
