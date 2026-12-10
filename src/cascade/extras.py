"""Imports of the packages that the optional extras install."""

import importlib
from types import ModuleType


def require(module: str, extra: str) -> ModuleType:
    """Import `module`. If it is missing, raise an ImportError that names the extra."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"{module} is not installed. Install the {extra!r} extra: uv sync --extra {extra}"
        ) from e
