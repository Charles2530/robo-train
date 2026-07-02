"""Kai0 training launch orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from frameworks.backend_runtime_env_payload import attach_runtime_env
from frameworks.backend_subprocess_runner import run_backend_subprocess_payload
from frameworks.kai0.backend_launch_spec import Kai0TrainingLaunchSpec
from frameworks.kai0.dataset_preparation import prepare_kai0_encode_dataset
from frameworks.backend_input_preflight import collect_backend_input_warnings
from frameworks.kai0.project_paths import PROJECT_ROOT, resolve_project_path
from frameworks.kai0.runtime_environment import build_kai0_runtime_env
from frameworks.kai0.source_checkout import resolve_kai0_source_checkout
from frameworks.kai0.train_command import build_kai0_train_command
from frameworks.kai0.train_profile_schema import Kai0TrainProfile


def build_kai0_training_launch_spec(
    profile: Kai0TrainProfile,
    *,
    exp_name: str | None = None,
    batch_size: int | None = None,
    num_train_steps: int | None = None,
    num_workers: int | None = None,
    encode_variant: str | None = None,
    source_root: str | Path | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> Kai0TrainingLaunchSpec:
    """Resolve a Kai0 backend command without executing it."""
    source = resolve_kai0_source_checkout(profile, source_root=source_root)
    env = build_kai0_runtime_env(profile, source, env_overrides=env_overrides)
    dataset_path = resolve_project_path(profile.data.dataset_path)
    prepared_dataset = None
    if encode_variant is not None:
        prepared_dataset = prepare_kai0_encode_dataset(
            profile,
            source,
            env,
            encode_variant=encode_variant,
            env_overrides=env_overrides,
        )
        dataset_path = prepared_dataset

    checkpoint_path = resolve_project_path(profile.checkpoint.params_path)
    run_name = exp_name or profile.run_name
    warnings = collect_backend_input_warnings(
        dataset_path=dataset_path,
        checkpoint_path=checkpoint_path,
        required_dataset_subdir=profile.data.required_subdir,
    )
    command = build_kai0_train_command(
        profile,
        source=source,
        dataset_path=dataset_path,
        checkpoint_path=checkpoint_path,
        run_name=run_name,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        num_workers=num_workers,
        env=env,
    )
    return Kai0TrainingLaunchSpec(
        cwd=source,
        command=command,
        env=env,
        log_path=PROJECT_ROOT / "logs" / f"{run_name}.log",
        dataset_path=dataset_path,
        checkpoint_path=checkpoint_path,
        prepared_dataset_path=prepared_dataset,
        preflight_warnings=warnings,
    )


def run_kai0_training_launch(spec: Kai0TrainingLaunchSpec) -> int:
    """Execute a resolved Kai0 launch command."""
    backend_payload = spec.as_payload()
    attach_runtime_env(backend_payload, spec.env)
    return run_backend_subprocess_payload(backend_payload)
