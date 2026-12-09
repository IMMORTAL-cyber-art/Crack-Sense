"""
Centralized configuration loader for Crack Sense.
Reads config/settings.json relative to the repository root without hardcoded local paths.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.json"


def get_project_root() -> Path:
    """Return the Crack Sense project root directory."""
    return PROJECT_ROOT


@lru_cache(maxsize=4)
def _read_settings_file(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_settings(settings_path: str | Path | None = None) -> dict[str, Any]:
    """Load a fresh copy of the Crack Sense settings dictionary."""
    env_override = os.environ.get("CRACKSENSE_CONFIG_PATH")
    target = Path(settings_path) if settings_path else (Path(env_override) if env_override else DEFAULT_SETTINGS_PATH)
    return deepcopy(_read_settings_file(str(target.resolve())))


def resolve_project_path(relative_or_abs: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a configured relative path against the project root (or base_dir)."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    return (root / p).resolve()


def clear_settings_cache() -> None:
    """Clear cached configuration (useful in tests)."""
    _read_settings_file.cache_clear()
