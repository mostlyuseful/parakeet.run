"""Helpers for feature-scoped optional runtime dependencies."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType


def require_optional_dependency(
    import_name: str, *, extra: str, purpose: str, package_name: str | None = None
) -> ModuleType:
    """Import an optional dependency or raise an actionable runtime error."""

    try:
        return import_module(import_name)
    except ImportError as exc:
        install_name = package_name or import_name
        raise RuntimeError(
            f"{purpose} requires optional dependency {install_name!r}. "
            f"Install it with `pip install 'parakeet-run[{extra}]'` or `uv pip install 'parakeet-run[{extra}]'`."
        ) from exc


def require_torch(*, purpose: str) -> ModuleType:
    return require_optional_dependency("torch", extra="nemotron", purpose=purpose)


def require_yaml(*, purpose: str) -> ModuleType:
    return require_optional_dependency("yaml", extra="nemotron", purpose=purpose, package_name="PyYAML")


def require_omegaconf(*, purpose: str) -> ModuleType:
    return require_optional_dependency("omegaconf", extra="nemotron", purpose=purpose)


def require_websockets_sync_client(*, purpose: str):
    websockets_sync_client = require_optional_dependency("websockets.sync.client", extra="server", purpose=purpose)
    return websockets_sync_client.connect
