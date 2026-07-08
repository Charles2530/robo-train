"""Dry-run train payload output formatting."""

from __future__ import annotations

import json
from typing import Any


def print_train_payload(payload: dict[str, Any], *, as_json: bool) -> None:
    """Print a resolved train payload as JSON or human-readable text."""
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return
    profile = payload["profile"]
    experiment = payload["experiment"]
    print("Training payload")
    print(f"- config: {profile['config_name']}")
    print(f"- experiment: {experiment['experiment_id']}")
    print(f"- dataset: {payload['checks']['dataset_path']}")
    print(f"- checkpoint: {payload['checks']['checkpoint']}")
    training = payload.get("training")
    if training:
        print(f"- training mode: {training['mode']}")
        print(f"- training log: {training['log_path']}")
        print(f"- training artifact: {training['artifact_path']}")
        for warning in training.get("preflight_warnings", []):
            print(f"- warning: {warning}")
