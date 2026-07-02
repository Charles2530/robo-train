"""Kai0 backend training command construction."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from frameworks.kai0.project_paths import PROJECT_ROOT
from frameworks.kai0.source_checkout import resolve_kai0_executable, resolve_kai0_python
from frameworks.kai0.train_profile_schema import Kai0TrainProfile


def build_kai0_train_command(
    profile: Kai0TrainProfile,
    *,
    source: Path,
    dataset_path: Path,
    checkpoint_path: Path,
    run_name: str,
    batch_size: int | None,
    num_train_steps: int | None,
    num_workers: int | None,
    env: Mapping[str, str],
) -> list[str]:
    """Build the concrete Kai0/OpenPI train command."""
    args = [
        profile.config_name,
        f"--exp_name={run_name}",
        f"--data.repo-id={dataset_path}",
        f"--batch_size={batch_size or default_kai0_batch_size(profile, env)}",
        f"--num_workers={profile.train.num_workers if num_workers is None else num_workers}",
        f"--num_train_steps={num_train_steps or profile.train.num_train_steps}",
        f"--log_interval={profile.train.log_interval}",
        f"--save_interval={profile.train.save_interval}",
        f"--keep_period={profile.train.keep_period}",
        f"--fsdp_devices={profile.train.fsdp_devices}",
        f"--checkpoint-base-dir={PROJECT_ROOT / 'checkpoints' / 'kai0' / 'runs'}",
        f"--assets-base-dir={PROJECT_ROOT / 'assets' / 'kai0'}",
    ]
    if profile.train.overwrite:
        args.append("--overwrite")
    if profile.train.resume:
        args.append("--resume")
    args.append("--wandb-enabled" if profile.train.wandb_enabled else "--no-wandb-enabled")

    if profile.launcher.type == "torchrun":
        args.append(f"--pytorch-weight-path={checkpoint_path}")
        nproc = profile.launcher.nproc_per_node or 1
        executable = resolve_kai0_executable(profile.launcher.torchrun_bin, source=source, fallback="torchrun")
        return [
            executable,
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={nproc}",
            "scripts/train_pytorch.py",
            *args,
        ]

    args.append(f"--weight-loader.params-path={checkpoint_path}")
    executable = resolve_kai0_python(profile, source=source)
    return [executable, profile.launcher.command, *args]


def default_kai0_batch_size(profile: Kai0TrainProfile, env: Mapping[str, str]) -> int:
    """Select Kai0 batch size defaults from visible device count."""
    single_card_bs = profile.train.single_card_batch_size
    if single_card_bs is not None and "," not in env.get("CUDA_VISIBLE_DEVICES", ""):
        return single_card_bs
    return profile.train.batch_size
