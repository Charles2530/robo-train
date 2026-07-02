"""Reusable PATH-like environment variable list operations."""

from __future__ import annotations

import os


def prepend_path_entry(path: str, current: str) -> str:
    """Prepend one path entry while avoiding duplicates."""
    if not current:
        return path
    parts = current.split(os.pathsep)
    if path in parts:
        return current
    return os.pathsep.join([path, *parts])


def prepend_path_entries(paths: list[str], current: str) -> str:
    """Prepend multiple path entries while preserving order."""
    current_parts = [part for part in current.split(os.pathsep) if part] if current else []
    unique_paths = []
    for path in paths:
        if path not in unique_paths:
            unique_paths.append(path)
    rest = [part for part in current_parts if part not in unique_paths]
    return os.pathsep.join([*unique_paths, *rest])
