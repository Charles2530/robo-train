"""Train CLI wrapper around shared backend subprocess execution."""

from __future__ import annotations

from typing import Any

from frameworks.backend_subprocess_runner import run_backend_subprocess_payload


def run_train_backend_payload(backend: dict[str, Any]) -> int:
    """Execute a resolved backend payload."""
    return run_backend_subprocess_payload(backend)
