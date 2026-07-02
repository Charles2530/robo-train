"""Kai0 project-root-relative path helpers."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a path relative to the Robo-Train project root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.absolute()
    return (PROJECT_ROOT / candidate).absolute()
