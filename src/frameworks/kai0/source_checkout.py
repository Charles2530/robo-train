"""Kai0/OpenPI source checkout and executable resolution."""

from __future__ import annotations

import os
from pathlib import Path

from frameworks.kai0.train_profile_schema import Kai0TrainProfile


def resolve_kai0_source_checkout(profile: Kai0TrainProfile, source_root: str | Path | None = None) -> Path:
    """Resolve and validate the Kai0/OpenPI source checkout."""
    configured_source = source_root or os.environ.get("KAI0_SOURCE_ROOT") or profile.launcher.source_root
    if not configured_source:
        raise ValueError(
            "Kai0 source root is not configured; set launcher.source_root in the profile or KAI0_SOURCE_ROOT"
        )
    source = Path(configured_source).expanduser().resolve()
    if not (source / "src" / "openpi").is_dir():
        raise FileNotFoundError(f"Kai0 source root does not look valid: {source}")
    return source


def resolve_kai0_python(profile: Kai0TrainProfile, *, source: Path) -> str:
    """Resolve the Python executable used to launch Kai0 commands."""
    configured = os.environ.get("KAI0_PYTHON") or profile.launcher.python_bin
    executable = resolve_kai0_executable(configured, source=source, fallback=None)
    if executable:
        return executable
    for candidate in profile.launcher.fallback_python_bins:
        executable = resolve_kai0_executable(candidate, source=source, fallback=None)
        if executable:
            return executable
    return "python"


def resolve_kai0_executable(configured: str | None, *, source: Path, fallback: str | None) -> str | None:
    """Resolve a Kai0 executable path relative to the source checkout."""
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = source / path
        if path.exists():
            return str(path)
    return fallback
