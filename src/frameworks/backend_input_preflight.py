"""Shared dataset and checkpoint preflight checks for backend payloads."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def collect_backend_input_warnings(
    *,
    dataset_path: Path,
    checkpoint_path: Path,
    required_dataset_subdir: str | None = None,
) -> list[str]:
    """Return warnings for missing dataset/checkpoint inputs."""
    warnings: list[str] = []
    required = dataset_path / required_dataset_subdir if required_dataset_subdir else dataset_path
    if not required.exists():
        warnings.append(f"dataset requirement missing: {required}")
    if not checkpoint_path.exists():
        warnings.append(f"checkpoint missing: {checkpoint_path}")
    return warnings


def require_backend_payload_inputs(payload: Mapping[str, Any]) -> None:
    """Fail if a backend payload's declared dataset or checkpoint inputs are missing."""
    missing = []
    checks = payload.get("checks", {})
    dataset_path = checks.get("dataset_path")
    required_subdir = checks.get("required_subdir")
    if dataset_path:
        dataset_root = Path(str(dataset_path))
        if required_subdir:
            dataset_root = dataset_root / str(required_subdir)
        if not dataset_root.exists():
            missing.append(f"dataset path: {dataset_root}")
    checkpoint = checks.get("checkpoint")
    if checkpoint and not Path(str(checkpoint)).exists():
        missing.append(f"checkpoint: {checkpoint}")
    if missing:
        raise SystemExit("missing required input paths:\n- " + "\n- ".join(missing))
