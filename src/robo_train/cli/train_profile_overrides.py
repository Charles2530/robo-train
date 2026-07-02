"""Training-profile override handling for CLI arguments."""

from __future__ import annotations

import argparse
from typing import Any


def apply_train_cli_overrides(profile: Any, args: argparse.Namespace) -> Any:
    """Apply generic train-parameter overrides to a framework profile."""
    train = getattr(profile, "train", None)
    if train is None or not hasattr(profile, "model_copy") or not hasattr(train, "model_copy"):
        return profile
    override_keys = [
        "log_interval",
        "save_interval",
        "keep_period",
        "fsdp_devices",
        "overwrite",
        "resume",
        "wandb_enabled",
    ]
    updates = {key: getattr(args, key) for key in override_keys if getattr(args, key) is not None}
    if not updates:
        return profile
    return profile.model_copy(update={"train": train.model_copy(update=updates)})
