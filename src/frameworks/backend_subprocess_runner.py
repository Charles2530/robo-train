"""Shared backend subprocess execution with log teeing."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any, Mapping

from frameworks.backend_runtime_env_payload import resolve_backend_subprocess_env


def run_backend_subprocess_payload(backend: Mapping[str, Any]) -> int:
    """Execute a backend payload command and tee stdout/stderr to its log file."""
    warnings = backend.get("preflight_warnings", [])
    if warnings:
        raise SystemExit("backend preflight failed:\n- " + "\n- ".join(warnings))
    log_path = Path(str(backend["log_path"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            backend["command"],
            cwd=backend["cwd"],
            env=resolve_backend_subprocess_env(backend),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return process.wait()
