"""Kai0 backend launch spec payload model."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from frameworks.backend_runtime_env_payload import summarize_backend_env
from frameworks.kai0.runtime_environment import KAI0_ENV_SUMMARY_KEYS


@dataclass(frozen=True)
class Kai0TrainingLaunchSpec:
    """Resolved Kai0 backend launch command."""

    cwd: Path
    command: list[str]
    env: dict[str, str]
    log_path: Path
    dataset_path: Path
    checkpoint_path: Path
    prepared_dataset_path: Path | None = None
    preflight_warnings: list[str] = field(default_factory=list)

    def as_payload(self) -> dict[str, object]:
        """Return a JSON-friendly view of the Kai0 launch command."""
        return {
            "cwd": str(self.cwd),
            "command": self.command,
            "env": summarize_backend_env(self.env, extra_keys=KAI0_ENV_SUMMARY_KEYS),
            "log_path": str(self.log_path),
            "dataset_path": str(self.dataset_path),
            "checkpoint_path": str(self.checkpoint_path),
            "prepared_dataset_path": str(self.prepared_dataset_path) if self.prepared_dataset_path else None,
            "preflight_warnings": self.preflight_warnings,
        }
