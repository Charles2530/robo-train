"""In-process Kai0-compatible training runner."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from frameworks.backend_input_preflight import collect_backend_input_warnings
from frameworks.kai0.train_profile_schema import Kai0TrainProfile
from robo_train.data.adapters.base_adapter import BaseAdapter
from robo_train.data.adapters.lerobot_adapter import LeRobotAdapter
from robo_train.data.adapters.synthetic_episode_adapter import SyntheticAdapter
from robo_train.data.processors.episode_processor_pipeline import EpisodeProcessorPipeline
from robo_train.scripts.generate_demo_data import default_validator_pipeline
from robo_train.training.torch_behavior_cloning_trainer import TorchBehaviorCloningTrainer
from robo_train.training.training_checkpoint_artifacts import CheckpointMetadata, TrainingArtifact


def build_in_process_training_plan(
    profile: Kai0TrainProfile,
    *,
    exp_name: str | None = None,
    batch_size: int | None = None,
    num_train_steps: int | None = None,
    num_workers: int | None = None,
    output_root: str | Path | None = None,
    synthetic_episodes: int | str | None = None,
    data_source: str | None = None,
    max_episodes: int | str | None = None,
    max_steps: int | str | None = None,
    image_height: int | str | None = None,
    image_width: int | str | None = None,
) -> dict[str, Any]:
    """Return the JSON-friendly training plan used by dry-run and execution."""
    from frameworks.kai0.profile_to_experiment_config import build_experiment_config

    experiment = build_experiment_config(
        profile,
        exp_name=exp_name,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        num_workers=num_workers,
    )
    root = Path(output_root or ".").resolve()
    run_name = experiment.experiment_id
    artifact_path = root / "checkpoints" / "kai0" / "runs" / run_name / "training_artifact.json"
    model_path = root / "checkpoints" / "kai0" / "runs" / run_name / "model.pt"
    metrics_path = root / "checkpoints" / "kai0" / "runs" / run_name / "metrics.jsonl"
    kai0_checkpoint_dir = root / "checkpoints" / "kai0" / profile.config_name / run_name
    legacy_kai0_run_dir = root / "checkpoints" / "kai0" / "runs" / profile.config_name / run_name
    log_path = root / "logs" / "kai0" / f"{run_name}.log"
    requested_episodes = _as_int(synthetic_episodes, default=3)
    dataset_path = Path(profile.data.dataset_path)
    checkpoint_path = Path(profile.checkpoint.params_path)
    warnings = collect_backend_input_warnings(
        dataset_path=dataset_path,
        checkpoint_path=checkpoint_path,
        required_dataset_subdir=profile.data.required_subdir,
    )
    local_checkpoint_candidates = _local_orbax_checkpoint_candidates(root=root, config_name=profile.config_name)
    reference_norm_stats = _reference_norm_stats_plan(profile=profile, candidates=local_checkpoint_candidates)
    source_mode = data_source or ("synthetic" if synthetic_episodes is not None else "auto")
    real_dataset_available = dataset_path.exists() and (dataset_path / "data").exists()
    use_real_dataset = source_mode == "real" or (source_mode == "auto" and real_dataset_available)
    default_image_height = int(profile.model.image_resolution[0]) if use_real_dataset else 16
    default_image_width = int(profile.model.image_resolution[1]) if use_real_dataset else 16
    resolved_image_height = _as_int(image_height, default=default_image_height)
    resolved_image_width = _as_int(image_width, default=default_image_width)
    return {
        "mode": "in_process",
        "runner": "TorchBehaviorCloningTrainer",
        "processor": "EpisodeProcessorPipeline.default",
        "policy": experiment.policy.policy_type,
        "config_name": profile.config_name,
        "script_name": profile.script_name,
        "run_name": run_name,
        "framework_family": profile.launcher.type,
        "launcher": profile.launcher.model_dump(mode="json"),
        "fsdp_devices": profile.train.fsdp_devices,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "wandb_enabled": profile.train.wandb_enabled,
        "wandb_mode": "enabled" if profile.train.wandb_enabled else "disabled",
        "train_algorithm": profile.train.algorithm,
        "data_source": "real" if use_real_dataset else "synthetic",
        "dataset_path": str(dataset_path),
        "checkpoint_path": str(checkpoint_path),
        "local_orbax_checkpoint_candidates": local_checkpoint_candidates,
        "reference_norm_stats_path": reference_norm_stats["path"],
        "reference_norm_stats_source": reference_norm_stats["source"],
        "synthetic_fallback": not use_real_dataset,
        "synthetic_episodes": requested_episodes,
        "max_episodes": _as_int(max_episodes, default=None if use_real_dataset else requested_episodes),
        "max_steps": _as_int(max_steps, default=None if use_real_dataset else 128),
        "image_height": resolved_image_height,
        "image_width": resolved_image_width,
        "image_resolution_source": (
            "override" if image_height is not None or image_width is not None else "profile" if use_real_dataset else "synthetic_default"
        ),
        "log_path": str(log_path),
        "artifact_path": str(artifact_path),
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "kai0_checkpoint_dir": str(kai0_checkpoint_dir),
        "legacy_kai0_run_dir": str(legacy_kai0_run_dir),
        "preflight_warnings": warnings,
    }


def run_in_process_training(
    profile: Kai0TrainProfile,
    *,
    exp_name: str | None = None,
    batch_size: int | None = None,
    num_train_steps: int | None = None,
    num_workers: int | None = None,
    output_root: str | Path | None = None,
    synthetic_episodes: int | str | None = None,
    seed: int | str | None = None,
    data_source: str | None = None,
    max_episodes: int | str | None = None,
    max_steps: int | str | None = None,
    image_height: int | str | None = None,
    image_width: int | str | None = None,
) -> int:
    """Run a Kai0 profile through the shared lightweight training stack."""
    from frameworks.kai0.profile_to_experiment_config import build_experiment_config

    experiment = build_experiment_config(
        profile,
        exp_name=exp_name,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        num_workers=num_workers,
    )
    plan = build_in_process_training_plan(
        profile,
        exp_name=exp_name,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        num_workers=num_workers,
        output_root=output_root,
        synthetic_episodes=synthetic_episodes,
        data_source=data_source,
        max_episodes=max_episodes,
        max_steps=max_steps,
        image_height=image_height,
        image_width=image_width,
    )
    runner_seed = _as_int(seed, default=experiment.seed)
    if plan["data_source"] == "real":
        adapter = _real_dataset_adapter(profile, plan)
        episodes = adapter.to_ir(profile.data.dataset_path)
        adapter_stats = {
            "adapter": type(adapter).__name__,
            "episodes": len(episodes),
            "max_episodes": int(plan["max_episodes"]) if plan["max_episodes"] is not None else None,
            "max_steps": int(plan["max_steps"]) if plan["max_steps"] is not None else None,
            "lazy_video_data": plan["max_episodes"] is None and plan["max_steps"] is None,
            "image_height": int(plan["image_height"]),
            "image_width": int(plan["image_width"]),
            "image_resolution_source": plan["image_resolution_source"],
            "action_horizon": profile.model.action_horizon,
            "action_representation": profile.action.representation,
            "control_mode": profile.action.control_mode,
            "label_source": profile.action.label_source,
            "use_next_state_as_action": profile.action.use_next_state_as_action,
            "use_delta_joint_actions": profile.action.use_delta_joint_actions,
            "dataset_path": profile.data.dataset_path,
            "format": profile.data.format,
            "real_dataset": True,
        }
    else:
        episode_count = int(plan["synthetic_episodes"])
        episodes = SyntheticAdapter(
            seed=runner_seed,
            steps=max(int(plan["max_steps"]), profile.model.action_horizon + 1),
            image_height=int(plan["image_height"]),
            image_width=int(plan["image_width"]),
            state_dim=profile.data.state_dim,
            fps=profile.data.fps,
            action_horizon=profile.model.action_horizon,
        ).to_ir({"episodes": episode_count})
        adapter_stats = {
            "adapter": "SyntheticAdapter",
            "episodes": episode_count,
            "seed": runner_seed,
            "image_height": int(plan["image_height"]),
            "image_width": int(plan["image_width"]),
            "image_resolution_source": plan["image_resolution_source"],
            "action_horizon": profile.model.action_horizon,
            "action_representation": profile.action.representation,
            "control_mode": profile.action.control_mode,
            "label_source": profile.action.label_source,
            "use_next_state_as_action": profile.action.use_next_state_as_action,
            "use_delta_joint_actions": profile.action.use_delta_joint_actions,
        }
    validation = default_validator_pipeline().validate_many(episodes)
    if not validation.passed:
        raise RuntimeError(f"{plan['data_source']} training data validation failed: {validation.errors}")

    processor = EpisodeProcessorPipeline.default(
        history_window=profile.model.action_horizon,
        action_horizon=profile.model.action_horizon,
        policy_fps=profile.data.fps,
    )
    reference_norm_stats = _load_norm_stats(Path(plan["reference_norm_stats_path"]))
    if reference_norm_stats is not None:
        processor.normalize.use_stats(reference_norm_stats)
    num_steps = int(experiment.trainer.kwargs["num_train_steps"])
    log_interval = int(experiment.trainer.kwargs["log_interval"])
    save_interval = int(experiment.trainer.kwargs["save_interval"])
    keep_period = int(experiment.trainer.kwargs["keep_period"])
    save_checkpoints = bool(experiment.trainer.kwargs.get("save_checkpoints", True))
    trainer = TorchBehaviorCloningTrainer(processor=processor, episodes=episodes, experiment=experiment)
    run_dir = Path(plan["artifact_path"]).parent
    kai0_checkpoint_dir = Path(plan["kai0_checkpoint_dir"])
    legacy_kai0_run_dir = Path(plan["legacy_kai0_run_dir"])
    log_path = Path(plan["log_path"])
    metrics_path = Path(plan["metrics_path"])
    kai0_metrics_path = kai0_checkpoint_dir / "metrics.jsonl"
    legacy_metrics_path = legacy_kai0_run_dir / "metrics.jsonl"
    resume_checkpoint = _prepare_run_outputs(
        run_dir=run_dir,
        mirror_dirs=[kai0_checkpoint_dir, legacy_kai0_run_dir],
        log_path=log_path,
        overwrite=profile.train.overwrite,
        resume=profile.train.resume,
    )
    saved_checkpoints: list[str] = []
    kai0_style_checkpoints: list[str] = []
    legacy_kai0_checkpoints: list[str] = []

    def save_step_checkpoint(step: int, metrics: dict[str, Any], model: Any, optimizer: Any) -> None:
        checkpoint_path = run_dir / str(step) / "model.pt"
        kai0_checkpoint_path = kai0_checkpoint_dir / str(step) / "model.pt"
        legacy_checkpoint_path = legacy_kai0_run_dir / str(step) / "model.pt"
        trainer.save_model_state(checkpoint_path, step=step, metrics=metrics, model=model, optimizer=optimizer)
        _copy_if_exists(checkpoint_path, kai0_checkpoint_path)
        _copy_if_exists(checkpoint_path, legacy_checkpoint_path)
        _write_kai0_checkpoint_sidecars(
            checkpoint_path.parent,
            step=step,
            metrics=metrics,
            norm_stats=processor.normalize.stats,
            optimizer=optimizer,
        )
        _write_kai0_checkpoint_sidecars(
            kai0_checkpoint_path.parent,
            step=step,
            metrics=metrics,
            norm_stats=processor.normalize.stats,
            optimizer=optimizer,
        )
        _write_kai0_checkpoint_sidecars(
            legacy_checkpoint_path.parent,
            step=step,
            metrics=metrics,
            norm_stats=processor.normalize.stats,
            optimizer=optimizer,
        )
        _write_norm_stats(run_dir / "norm_stats.json", processor.normalize.stats)
        _write_norm_stats(kai0_checkpoint_dir / "norm_stats.json", processor.normalize.stats)
        _write_norm_stats(legacy_kai0_run_dir / "norm_stats.json", processor.normalize.stats)
        (run_dir / "latest_step.txt").write_text(str(step), encoding="utf-8")
        (kai0_checkpoint_dir / "latest_step.txt").write_text(str(step), encoding="utf-8")
        (legacy_kai0_run_dir / "latest_step.txt").write_text(str(step), encoding="utf-8")
        saved_checkpoints.append(str(checkpoint_path))
        kai0_style_checkpoints.append(str(kai0_checkpoint_path))
        legacy_kai0_checkpoints.append(str(legacy_checkpoint_path))
        _prune_checkpoints(run_dir, keep_period=keep_period)
        _prune_checkpoints(kai0_checkpoint_dir, keep_period=keep_period)
        _prune_checkpoints(legacy_kai0_run_dir, keep_period=keep_period)

    def progress_callback(event: dict[str, Any]) -> None:
        _print_training_progress(event)
        _append_metrics_line(metrics_path, event)
        _append_metrics_line(kai0_metrics_path, event)
        _append_metrics_line(legacy_metrics_path, event)

    summary = trainer.train(
        num_steps=num_steps,
        log_interval=log_interval,
        learning_rate=experiment.trainer.learning_rate,
        progress_callback=progress_callback,
        checkpoint_callback=save_step_checkpoint if save_checkpoints else None,
        save_interval=save_interval,
        resume_checkpoint=resume_checkpoint,
    )
    model_path = Path(plan["model_path"])
    if save_checkpoints:
        trainer.save_model(model_path, summary=summary)
        _copy_if_exists(model_path, kai0_checkpoint_dir / "model.pt")
        _copy_if_exists(model_path, legacy_kai0_run_dir / "model.pt")
    _write_norm_stats(run_dir / "norm_stats.json", processor.normalize.stats)
    _write_norm_stats(kai0_checkpoint_dir / "norm_stats.json", processor.normalize.stats)
    _write_norm_stats(legacy_kai0_run_dir / "norm_stats.json", processor.normalize.stats)
    if profile.train.wandb_enabled:
        _write_wandb_id(run_dir / "wandb_id.txt", experiment.experiment_id)
        _write_wandb_id(kai0_checkpoint_dir / "wandb_id.txt", experiment.experiment_id)
    _write_wandb_id(legacy_kai0_run_dir / "wandb_id.txt", experiment.experiment_id)
    norm_stats_summary = _norm_stats_summary(processor.normalize.stats)
    model_shape_summary = summary.get("model_shape_summary", {})
    selected_orbax_projection_candidate = _select_orbax_projection_candidate(
        candidates=plan["local_orbax_checkpoint_candidates"],
        local_shapes=model_shape_summary,
    )
    orbax_projection_shapes = selected_orbax_projection_candidate.get("projection_shapes", {})
    orbax_projection_compatibility = _projection_compatibility_report(
        local_shapes=model_shape_summary,
        orbax_shapes=orbax_projection_shapes,
    )
    paligemma_prefix_compatibility = _paligemma_prefix_compatibility_report(
        local_shapes=model_shape_summary,
        paligemma_shapes=selected_orbax_projection_candidate.get("paligemma_shapes", {}),
    )
    orbax_restore_coverage = _orbax_restore_coverage_report(
        selected_candidate=selected_orbax_projection_candidate,
        local_shapes=model_shape_summary,
        executed_llm_paths=_executed_llm_paths(summary),
    )
    kai0_alignment_warnings = _kai0_alignment_warnings(orbax_restore_coverage=orbax_restore_coverage)
    checkpoint_metrics = {key: float(value) for key, value in summary.items() if isinstance(value, int | float)}
    checkpoint_metrics.update(_orbax_restore_coverage_metrics(orbax_restore_coverage))
    artifact = TrainingArtifact(
        checkpoint=CheckpointMetadata(
            checkpoint_id=f"{experiment.experiment_id}-step-{summary['steps_completed']}",
            experiment_id=experiment.experiment_id,
            step=int(summary["steps_completed"]),
            metrics=checkpoint_metrics,
            policy_type=experiment.policy.policy_type,
            dataset_ids=experiment.dataset_ids,
            created_by="frameworks.kai0.in_process_training",
            metadata={
                "framework": "kai0",
                "runner": plan["runner"],
                "data_source": plan["data_source"],
                "synthetic_fallback": plan["synthetic_fallback"],
                "adapter_stats": adapter_stats,
                "profile": profile.config_name,
                "script_name": profile.script_name,
                "run_name": experiment.experiment_id,
                "framework_family": plan["framework_family"],
                "launcher": plan["launcher"],
                "train_algorithm": plan["train_algorithm"],
                "fsdp_devices": plan["fsdp_devices"],
                "cuda_visible_devices": plan["cuda_visible_devices"],
                "device": str(summary.get("device", "")),
                "torch_cuda_available": bool(summary.get("torch_cuda_available", False)),
                "torch_cuda_device_count": int(summary.get("torch_cuda_device_count", 0)),
                "selected_device_type": str(summary.get("selected_device_type", "")),
                "selected_cuda_index": int(summary.get("selected_cuda_index", -1)),
                "data_parallel_enabled": bool(summary.get("data_parallel_enabled", False)),
                "data_parallel_device_count": int(summary.get("data_parallel_device_count", 1)),
                "data_parallel_device_ids": list(summary.get("data_parallel_device_ids", [])),
                "wandb_enabled": plan["wandb_enabled"],
                "wandb_mode": plan["wandb_mode"],
                "learning_rate": float(experiment.trainer.learning_rate),
                "save_checkpoints": save_checkpoints,
                "checkpoint_path": plan["checkpoint_path"],
                "local_orbax_checkpoint_candidates": plan["local_orbax_checkpoint_candidates"],
                "reference_norm_stats_path": plan["reference_norm_stats_path"],
                "reference_norm_stats_source": plan["reference_norm_stats_source"],
                "reference_norm_stats_loaded": reference_norm_stats is not None,
                "image_height": plan["image_height"],
                "image_width": plan["image_width"],
                "image_resolution_source": plan["image_resolution_source"],
                "pretrained_checkpoint_status": str(summary.get("pretrained_checkpoint_status", "")),
                "pretrained_checkpoint_file": str(summary.get("pretrained_checkpoint_file", "")),
                "pretrained_checkpoint_loaded": bool(summary.get("pretrained_checkpoint_loaded", False)),
                "pretrained_loaded_key_summaries": list(summary.get("pretrained_loaded_key_summaries", [])),
                "model_class": str(summary.get("model_class", "")),
                "vision_encoder_backend": str(summary.get("vision_encoder_backend", "")),
                "language_encoder_backend": str(summary.get("language_encoder_backend", "")),
                "restore_prefix_llm_parameters": bool(summary.get("restore_prefix_llm_parameters", False)),
                "has_prefix_llm_parameter_bank": bool(summary.get("has_prefix_llm_parameter_bank", False)),
                "execute_prefix_llm_tokens": bool(summary.get("execute_prefix_llm_tokens", False)),
                "execute_prefix_llm_context": bool(summary.get("execute_prefix_llm_context", False)),
                "cache_prefix_context": bool(summary.get("cache_prefix_context", False)),
                "cached_prefix_context": bool(summary.get("cached_prefix_context", False)),
                "cached_prefix_context_shape": list(summary.get("cached_prefix_context_shape", [])),
                "cached_prefix_llm_executed": bool(summary.get("cached_prefix_llm_executed", False)),
                "on_demand_prefix_context": bool(summary.get("on_demand_prefix_context", False)),
                "on_demand_prefix_llm_executed": bool(summary.get("on_demand_prefix_llm_executed", False)),
                "sampled_prefix_cache": bool(summary.get("sampled_prefix_cache", False)),
                "prefix_cache_sample_count": int(summary.get("prefix_cache_sample_count", 0)),
                "eval_window_count": int(summary.get("eval_window_count", 0)),
                "prefix_encoder_frozen_for_cache": bool(summary.get("prefix_encoder_frozen_for_cache", False)),
                "restore_suffix_llm_parameters": bool(summary.get("restore_suffix_llm_parameters", False)),
                "has_suffix_llm_parameter_bank": bool(summary.get("has_suffix_llm_parameter_bank", False)),
                "execute_suffix_llm_parameters": bool(summary.get("execute_suffix_llm_parameters", False)),
                "prompt_tokenizer_backend": str(summary.get("prompt_tokenizer_backend", "")),
                "prompt_sentencepiece_model_path": str(summary.get("prompt_sentencepiece_model_path", "")),
                "freeze_prompt_embedding": bool(summary.get("freeze_prompt_embedding", False)),
                "model_shape_summary": model_shape_summary,
                "selected_orbax_projection_candidate": selected_orbax_projection_candidate,
                "orbax_projection_shapes": orbax_projection_shapes,
                "orbax_projection_compatibility": orbax_projection_compatibility,
                "paligemma_prefix_compatibility": paligemma_prefix_compatibility,
                "orbax_restore_coverage": orbax_restore_coverage,
                "kai0_alignment_warnings": kai0_alignment_warnings,
                "model_path": str(model_path),
                "metrics_path": str(metrics_path),
                "norm_stats_path": str(run_dir / "norm_stats.json"),
                "kai0_norm_stats_path": str(kai0_checkpoint_dir / "norm_stats.json"),
                "legacy_norm_stats_path": str(legacy_kai0_run_dir / "norm_stats.json"),
                "norm_stats_summary": norm_stats_summary,
                "norm_stats_state_dim": norm_stats_summary.get("state", {}).get("mean_dim", 0),
                "norm_stats_action_dim": norm_stats_summary.get("action", {}).get("mean_dim", 0),
                "norm_stats_match_original_state_dim": norm_stats_summary.get("state", {}).get("mean_dim", 0)
                == int(summary.get("original_state_dim", 0)),
                "norm_stats_match_original_action_dim": norm_stats_summary.get("action", {}).get("mean_dim", 0)
                == int(summary.get("original_action_dim", 0)),
                "norm_stats_match_padded_state_dim": norm_stats_summary.get("state", {}).get("mean_dim", 0)
                == int(summary.get("padded_state_dim", 0)),
                "norm_stats_match_padded_action_dim": norm_stats_summary.get("action", {}).get("mean_dim", 0)
                == int(summary.get("padded_action_dim", 0)),
                "saved_checkpoints": saved_checkpoints,
                "kai0_checkpoint_dir": str(kai0_checkpoint_dir),
                "legacy_kai0_run_dir": str(legacy_kai0_run_dir),
                "kai0_style_checkpoints": kai0_style_checkpoints,
                "legacy_kai0_checkpoints": legacy_kai0_checkpoints,
                "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else "",
            },
        ),
        config_snapshot=experiment.model_dump(mode="json"),
        processor_stats=processor.normalize.stats,
        adapter_stats=adapter_stats,
    )
    artifact_path = Path(plan["artifact_path"])
    artifact.to_json(artifact_path)
    _copy_if_exists(artifact_path, kai0_checkpoint_dir / "training_artifact.json")
    _copy_if_exists(artifact_path, legacy_kai0_run_dir / "training_artifact.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "training": plan,
                "summary": summary,
                "runtime": {
                    "framework_family": plan["framework_family"],
                    "launcher": plan["launcher"],
                    "train_algorithm": plan["train_algorithm"],
                    "fsdp_devices": plan["fsdp_devices"],
                    "cuda_visible_devices": plan["cuda_visible_devices"],
                    "device": str(summary.get("device", "")),
                    "torch_cuda_available": bool(summary.get("torch_cuda_available", False)),
                    "torch_cuda_device_count": int(summary.get("torch_cuda_device_count", 0)),
                    "selected_device_type": str(summary.get("selected_device_type", "")),
                    "selected_cuda_index": int(summary.get("selected_cuda_index", -1)),
                    "data_parallel_enabled": bool(summary.get("data_parallel_enabled", False)),
                    "data_parallel_device_count": int(summary.get("data_parallel_device_count", 1)),
                    "data_parallel_device_ids": list(summary.get("data_parallel_device_ids", [])),
                    "wandb_enabled": plan["wandb_enabled"],
                    "wandb_mode": plan["wandb_mode"],
                    "checkpoint_path": plan["checkpoint_path"],
                    "local_orbax_checkpoint_candidates": plan["local_orbax_checkpoint_candidates"],
                    "reference_norm_stats_path": plan["reference_norm_stats_path"],
                    "reference_norm_stats_source": plan["reference_norm_stats_source"],
                    "reference_norm_stats_loaded": reference_norm_stats is not None,
                    "image_height": plan["image_height"],
                    "image_width": plan["image_width"],
                    "image_resolution_source": plan["image_resolution_source"],
                    "pretrained_checkpoint_status": str(summary.get("pretrained_checkpoint_status", "")),
                    "pretrained_checkpoint_file": str(summary.get("pretrained_checkpoint_file", "")),
                    "pretrained_checkpoint_loaded": bool(summary.get("pretrained_checkpoint_loaded", False)),
                    "pretrained_loaded_key_summaries": list(summary.get("pretrained_loaded_key_summaries", [])),
                    "restore_prefix_llm_parameters": bool(summary.get("restore_prefix_llm_parameters", False)),
                    "has_prefix_llm_parameter_bank": bool(summary.get("has_prefix_llm_parameter_bank", False)),
                    "execute_prefix_llm_tokens": bool(summary.get("execute_prefix_llm_tokens", False)),
                    "execute_prefix_llm_context": bool(summary.get("execute_prefix_llm_context", False)),
                    "restore_suffix_llm_parameters": bool(summary.get("restore_suffix_llm_parameters", False)),
                    "has_suffix_llm_parameter_bank": bool(summary.get("has_suffix_llm_parameter_bank", False)),
                    "execute_suffix_llm_parameters": bool(summary.get("execute_suffix_llm_parameters", False)),
                    "prompt_tokenizer_backend": str(summary.get("prompt_tokenizer_backend", "")),
                    "prompt_sentencepiece_model_path": str(summary.get("prompt_sentencepiece_model_path", "")),
                    "freeze_prompt_embedding": bool(summary.get("freeze_prompt_embedding", False)),
                    "model_shape_summary": model_shape_summary,
                    "selected_orbax_projection_candidate": selected_orbax_projection_candidate,
                    "orbax_projection_shapes": orbax_projection_shapes,
                    "orbax_projection_compatibility": orbax_projection_compatibility,
                    "paligemma_prefix_compatibility": paligemma_prefix_compatibility,
                    "orbax_restore_coverage": orbax_restore_coverage,
                    "kai0_alignment_warnings": kai0_alignment_warnings,
                    "norm_stats_path": str(run_dir / "norm_stats.json"),
                    "norm_stats_summary": norm_stats_summary,
                },
                "artifact_path": str(artifact_path),
                "model_path": str(model_path),
                "metrics_path": str(metrics_path),
                "saved_checkpoints": saved_checkpoints,
                "kai0_checkpoint_dir": str(kai0_checkpoint_dir),
                "legacy_kai0_run_dir": str(legacy_kai0_run_dir),
                "kai0_style_checkpoints": kai0_style_checkpoints,
                "legacy_kai0_checkpoints": legacy_kai0_checkpoints,
                "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else "",
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Kai0 in-process training completed: {log_path}")
    print(f"Kai0 training artifact: {artifact_path}")
    return 0


def _as_int(value: int | str | None, *, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _prepare_run_outputs(
    *,
    run_dir: Path,
    mirror_dirs: list[Path],
    log_path: Path,
    overwrite: bool,
    resume: bool,
) -> Path | None:
    output_dirs = [run_dir, *mirror_dirs]
    existing = [path for path in output_dirs if path.exists()]
    if resume:
        checkpoint = next((candidate for path in output_dirs if (candidate := _latest_checkpoint(path)) is not None), None)
        if checkpoint is None:
            raise RuntimeError(f"cannot resume because no latest checkpoint exists under {run_dir}")
        return checkpoint
    if existing and not overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise RuntimeError(f"training output already exists: {paths}; use --overwrite or --resume")
    if overwrite:
        for path in existing:
            shutil.rmtree(path)
        if log_path.exists():
            log_path.unlink()
    return None


def _copy_if_exists(source: Path, destination: Path) -> None:
    if not source.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _write_wandb_id(path: Path, run_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run_name, encoding="utf-8")


def _latest_checkpoint(run_dir: Path) -> Path | None:
    latest_numeric_step = _latest_numeric_step(run_dir)
    if latest_numeric_step is not None:
        checkpoint = run_dir / str(latest_numeric_step) / "model.pt"
        if checkpoint.is_file():
            return checkpoint
    marker = run_dir / "latest_step.txt"
    if not marker.is_file():
        return None
    step = marker.read_text(encoding="utf-8").strip()
    checkpoint = run_dir / step / "model.pt"
    return checkpoint if checkpoint.is_file() else None


def _latest_numeric_step(run_dir: Path) -> int | None:
    if not run_dir.is_dir():
        return None
    steps = [int(path.name) for path in run_dir.iterdir() if path.is_dir() and path.name.isdigit()]
    return max(steps) if steps else None


def _prune_checkpoints(run_dir: Path, *, keep_period: int) -> None:
    latest_step = _latest_numeric_step(run_dir)
    if latest_step is None:
        return
    for path in run_dir.iterdir():
        if not path.is_dir() or not path.name.isdigit():
            continue
        step = int(path.name)
        keep_for_period = keep_period > 0 and step % keep_period == 0
        if step != latest_step and not keep_for_period:
            shutil.rmtree(path)


def _write_kai0_checkpoint_sidecars(
    checkpoint_dir: Path,
    *,
    step: int,
    metrics: dict[str, Any],
    norm_stats: dict[str, dict[str, list[float]]],
    optimizer: Any,
) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "item_handlers": {
            "assets": "openpi.training.checkpoints.CallbackHandler",
            "params": "robo_train.training.torch_behavior_cloning_trainer.TorchBehaviorCloningTrainer",
            "train_state": "robo_train.training.torch_behavior_cloning_trainer.TorchBehaviorCloningTrainer",
        },
        "metrics": _json_safe(metrics),
        "performance_metrics": {},
        "custom_metadata": {
            "format": "robo_train_kai0_compat",
            "step": step,
            "root_model": "model.pt",
            "params_model": "params/model.pt",
            "optimizer": "train_state/optimizer.pt",
            "metadata": "metadata.pt",
        },
    }
    (checkpoint_dir / "_CHECKPOINT_METADATA").write_text(
        json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    params_dir = checkpoint_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(checkpoint_dir / "model.pt", params_dir / "model.pt")
    train_state_dir = checkpoint_dir / "train_state"
    train_state_dir.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(checkpoint_dir / "model.pt", train_state_dir / "train_state.pt")
    torch.save(optimizer.state_dict(), train_state_dir / "optimizer.pt")
    torch.save({"global_step": step, "metrics": metrics}, checkpoint_dir / "metadata.pt")
    _write_norm_stats(checkpoint_dir / "assets" / "norm_stats.json", norm_stats)


def _write_norm_stats(path: Path, norm_stats: dict[str, dict[str, list[float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"norm_stats": norm_stats}, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _load_norm_stats(path: Path) -> dict[str, dict[str, list[float]]] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    norm_stats = payload.get("norm_stats", payload)
    if not isinstance(norm_stats, dict):
        return None
    if "action" not in norm_stats and "actions" in norm_stats:
        norm_stats["action"] = norm_stats["actions"]
    return norm_stats


def _norm_stats_summary(norm_stats: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for stream_name, stats in norm_stats.items():
        summary[stream_name] = {
            "mean_dim": len(stats.get("mean", [])),
            "std_dim": len(stats.get("std", [])),
        }
    return summary


def _reference_norm_stats_plan(*, profile: Kai0TrainProfile, candidates: list[dict[str, Any]]) -> dict[str, str]:
    if profile.data.norm_stats_path:
        return {"path": profile.data.norm_stats_path, "source": "profile"}
    selected_candidate = _select_orbax_projection_candidate(
        candidates=candidates,
        local_shapes=_expected_projection_shape_summary(profile),
    )
    checkpoint_dir = selected_candidate.get("checkpoint_dir", "")
    if checkpoint_dir:
        norm_stats_path = Path(str(checkpoint_dir)) / "assets" / "norm_stats.json"
        if norm_stats_path.is_file():
            return {"path": str(norm_stats_path), "source": "compatible_orbax_candidate"}
    return {"path": "", "source": "none"}


def _expected_projection_shape_summary(profile: Kai0TrainProfile) -> dict[str, dict[str, list[int]]]:
    action_dim = int(profile.model.max_action_dim)
    expert_dim = int(profile.model.action_expert_hidden_dim)
    time_dim = int(profile.model.time_embedding_dim)
    prefix_dim = int(profile.model.prefix_hidden_dim)
    prompt_vocab = int(profile.model.prompt_vocab_size)
    prompt_restored_vocab = int(profile.model.prompt_restored_vocab_size)
    prompt_fallback_buckets = int(profile.model.prompt_fallback_bucket_count)
    return {
        "action_in_proj": {"weight": [expert_dim, action_dim], "bias": [expert_dim]},
        "time_mlp_in": {"weight": [expert_dim, time_dim], "bias": [expert_dim]},
        "time_mlp_out": {"weight": [expert_dim, expert_dim], "bias": [expert_dim]},
        "action_out_proj": {"weight": [action_dim, expert_dim], "bias": [action_dim]},
        "prefix_paligemma_patch_embedding": {"weight": [1152, 3, 14, 14], "bias": [1152]},
        "prefix_paligemma_encoder_norm": {"weight": [1152], "bias": [1152]},
        "prefix_paligemma_projection": {"weight": [prefix_dim, 1152], "bias": [prefix_dim]},
        "prefix_paligemma_pos_embedding": {"": [1, 256, 1152]},
        "prefix_prompt_embedding": {
            "weight": [prompt_restored_vocab, prefix_dim],
            "vocab_size": [prompt_vocab],
            "restored_vocab_size": [prompt_restored_vocab],
            "fallback_bucket_count": [prompt_fallback_buckets],
        },
        "prefix_prompt_final_norm": {"weight": [prefix_dim], "bias": [prefix_dim]},
        "prefix_context_proj": {"weight": [prefix_dim, prefix_dim], "bias": [prefix_dim]},
    }


def _local_orbax_checkpoint_candidates(*, root: Path, config_name: str, limit: int = 5) -> list[dict[str, Any]]:
    candidates: list[tuple[int, Path]] = []
    search_root = root / "checkpoints" / "kai0" / "runs" / config_name
    if not search_root.is_dir():
        return []
    for metadata_path in search_root.glob("*/*/_CHECKPOINT_METADATA"):
        step_dir = metadata_path.parent
        if not step_dir.name.isdigit():
            continue
        if not _is_orbax_checkpoint_dir(step_dir):
            continue
        candidates.append((int(step_dir.name), step_dir))
    candidates.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    return [
        {
            "step": step,
            "checkpoint_dir": str(path),
            "params_path": str(path / "params"),
            "train_state_path": str(path / "train_state"),
            "params_summary": _orbax_params_metadata_summary(path / "params"),
        }
        for step, path in candidates[:limit]
    ]


def _is_orbax_checkpoint_dir(path: Path) -> bool:
    return (
        (path / "params" / "_METADATA").is_file()
        or (path / "params" / "manifest.ocdbt").is_file()
        or (path / "params" / "ocdbt.process_0").exists()
        or (path / "train_state" / "_METADATA").is_file()
        or (path / "train_state" / "manifest.ocdbt").is_file()
        or (path / "train_state" / "ocdbt.process_0").exists()
    )


def _orbax_params_metadata_summary(params_path: Path, *, sample_limit: int = 8) -> dict[str, Any]:
    metadata_path = params_path / "_METADATA"
    if not metadata_path.is_file():
        return {"format": "orbax", "metadata_available": False}
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"format": "orbax", "metadata_available": False, "metadata_error": type(exc).__name__}
    tree_metadata = payload.get("tree_metadata", {})
    if not isinstance(tree_metadata, dict):
        return {"format": "orbax", "metadata_available": False, "metadata_error": "missing_tree_metadata"}
    top_modules: dict[str, int] = {}
    shape_samples: list[dict[str, Any]] = []
    for raw_key, item in tree_metadata.items():
        key_parts = _parse_orbax_key_tuple(raw_key)
        if len(key_parts) > 1:
            top_modules[key_parts[1]] = top_modules.get(key_parts[1], 0) + 1
        value_metadata = item.get("value_metadata", {}) if isinstance(item, dict) else {}
        shape = value_metadata.get("write_shape") if isinstance(value_metadata, dict) else None
        if len(shape_samples) < sample_limit:
            shape_samples.append({"key": raw_key, "shape": shape if isinstance(shape, list) else []})
    return {
        "format": "orbax",
        "metadata_available": True,
        "param_key_count": len(tree_metadata),
        "top_modules": dict(sorted(top_modules.items())),
        "param_keys": _orbax_param_key_details(tree_metadata),
        "projection_shapes": _orbax_projection_shapes(tree_metadata),
        "paligemma_shapes": _orbax_paligemma_shapes(tree_metadata),
        "shape_samples": shape_samples,
    }


def _parse_orbax_key_tuple(raw_key: str) -> list[str]:
    stripped = raw_key.strip()
    if not stripped.startswith("(") or not stripped.endswith(")"):
        return []
    parts = []
    for item in stripped.strip("()").split(","):
        cleaned = item.strip().strip("'\"")
        if cleaned:
            parts.append(cleaned)
    return parts


def _orbax_param_key_details(tree_metadata: dict[str, Any]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for raw_key, item in tree_metadata.items():
        key_parts = _parse_orbax_key_tuple(raw_key)
        normalized_parts = key_parts[1:] if key_parts and key_parts[0] == "params" else key_parts
        if normalized_parts and normalized_parts[-1] == "value":
            normalized_parts = normalized_parts[:-1]
        value_metadata = item.get("value_metadata", {}) if isinstance(item, dict) else {}
        shape = value_metadata.get("write_shape") if isinstance(value_metadata, dict) else None
        details.append(
            {
                "key": ".".join(normalized_parts),
                "raw_key": raw_key,
                "module": normalized_parts[0] if normalized_parts else "",
                "shape": shape if isinstance(shape, list) else [],
            }
        )
    return sorted(details, key=lambda item: str(item["key"]))


def _orbax_projection_shapes(tree_metadata: dict[str, Any]) -> dict[str, dict[str, list[int]]]:
    projection_modules = {"action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"}
    shapes: dict[str, dict[str, list[int]]] = {}
    for raw_key, item in tree_metadata.items():
        key_parts = _parse_orbax_key_tuple(raw_key)
        if len(key_parts) < 4 or key_parts[1] not in projection_modules:
            continue
        value_metadata = item.get("value_metadata", {}) if isinstance(item, dict) else {}
        shape = value_metadata.get("write_shape") if isinstance(value_metadata, dict) else None
        if isinstance(shape, list):
            shapes.setdefault(key_parts[1], {})[key_parts[-2]] = shape
    return dict(sorted(shapes.items()))


def _orbax_paligemma_shapes(tree_metadata: dict[str, Any]) -> dict[str, list[int]]:
    wanted_suffixes = {
        ("PaliGemma", "img", "embedding", "kernel"): "img_embedding_kernel",
        ("PaliGemma", "img", "embedding", "bias"): "img_embedding_bias",
        ("PaliGemma", "img", "Transformer", "encoder_norm", "scale"): "img_encoder_norm_scale",
        ("PaliGemma", "img", "Transformer", "encoder_norm", "bias"): "img_encoder_norm_bias",
        ("PaliGemma", "img", "head", "kernel"): "img_head_kernel",
        ("PaliGemma", "img", "head", "bias"): "img_head_bias",
        ("PaliGemma", "img", "pos_embedding"): "img_pos_embedding",
        ("PaliGemma", "llm", "embedder", "input_embedding"): "llm_input_embedding",
        ("PaliGemma", "llm", "final_norm", "scale"): "llm_final_norm_scale",
    }
    shapes: dict[str, list[int]] = {}
    for raw_key, item in tree_metadata.items():
        key_parts = _parse_orbax_key_tuple(raw_key)
        if len(key_parts) < 2 or key_parts[1] != "PaliGemma":
            continue
        value_metadata = item.get("value_metadata", {}) if isinstance(item, dict) else {}
        shape = value_metadata.get("write_shape") if isinstance(value_metadata, dict) else None
        if not isinstance(shape, list):
            continue
        normalized_parts = tuple(part for part in key_parts[1:] if part != "value")
        for suffix, name in wanted_suffixes.items():
            if normalized_parts == suffix:
                shapes[name] = shape
    return dict(sorted(shapes.items()))


def _first_orbax_projection_shapes(candidates: list[dict[str, Any]]) -> dict[str, dict[str, list[int]]]:
    for candidate in candidates:
        params_summary = candidate.get("params_summary", {})
        projection_shapes = params_summary.get("projection_shapes", {}) if isinstance(params_summary, dict) else {}
        if projection_shapes:
            return projection_shapes
    return {}


def _select_orbax_projection_candidate(
    *,
    candidates: list[dict[str, Any]],
    local_shapes: Any,
) -> dict[str, Any]:
    fallback: dict[str, Any] = {}
    for candidate in candidates:
        params_summary = candidate.get("params_summary", {})
        projection_shapes = params_summary.get("projection_shapes", {}) if isinstance(params_summary, dict) else {}
        if not projection_shapes:
            continue
        report = _projection_compatibility_report(local_shapes=local_shapes, orbax_shapes=projection_shapes)
        selected = {
            "step": candidate.get("step"),
            "checkpoint_dir": candidate.get("checkpoint_dir", ""),
            "params_path": candidate.get("params_path", ""),
            "params_summary": params_summary,
            "projection_shapes": projection_shapes,
            "paligemma_shapes": params_summary.get("paligemma_shapes", {}) if isinstance(params_summary, dict) else {},
            "compatibility": report,
        }
        if report.get("compatible") is True:
            return selected
        if not fallback:
            fallback = selected
    if fallback:
        return fallback
    return {"projection_shapes": {}, "compatibility": {"compatible": False, "reason": "missing_projection_shapes"}}


def _projection_compatibility_report(
    *,
    local_shapes: Any,
    orbax_shapes: dict[str, dict[str, list[int]]],
) -> dict[str, Any]:
    if not isinstance(local_shapes, dict) or not orbax_shapes:
        return {"compatible": False, "reason": "missing_local_or_orbax_shapes", "modules": {}}
    module_map = {
        "action_in_proj": "action_in_proj",
        "time_mlp_in": "time_mlp_in",
        "time_mlp_out": "time_mlp_out",
        "action_out_proj": "action_out_proj",
    }
    modules: dict[str, dict[str, Any]] = {}
    compatible = True
    for orbax_name, local_name in module_map.items():
        orbax_module = orbax_shapes.get(orbax_name, {})
        local_module = local_shapes.get(local_name, {}) if isinstance(local_shapes.get(local_name, {}), dict) else {}
        local_kernel = _torch_weight_as_jax_kernel_shape(local_module.get("weight", []))
        local_bias = local_module.get("bias", [])
        kernel_match = local_kernel == orbax_module.get("kernel")
        bias_match = local_bias == orbax_module.get("bias")
        module_compatible = kernel_match and bias_match
        compatible = compatible and module_compatible
        modules[orbax_name] = {
            "compatible": module_compatible,
            "local_module": local_name,
            "local_kernel_shape_as_jax": local_kernel,
            "orbax_kernel_shape": orbax_module.get("kernel", []),
            "local_bias_shape": local_bias,
            "orbax_bias_shape": orbax_module.get("bias", []),
            "kernel_match": kernel_match,
            "bias_match": bias_match,
        }
    return {
        "compatible": compatible,
        "reason": "all_projection_shapes_match" if compatible else "projection_shape_mismatch",
        "modules": modules,
    }


def _paligemma_prefix_compatibility_report(*, local_shapes: Any, paligemma_shapes: Any) -> dict[str, Any]:
    if not isinstance(local_shapes, dict) or not isinstance(paligemma_shapes, dict) or not paligemma_shapes:
        return {"compatible": False, "reason": "missing_local_or_paligemma_shapes", "checks": {}}

    local_image_width = _last_dim(local_shapes.get("prefix_paligemma_patch_embedding", {}).get("weight", []), dim=0)
    if local_image_width == 0:
        local_image_width = _last_dim(local_shapes.get("prefix_image_patch_out", {}).get("weight", []), dim=0)
    local_prompt_shape = local_shapes.get("prefix_prompt_embedding", {}).get("weight", [])
    local_prompt_vocab = _last_dim(
        local_shapes.get("prefix_prompt_embedding", {}).get("vocab_size", local_prompt_shape), dim=0
    )
    local_prompt_restored_vocab = _last_dim(
        local_shapes.get("prefix_prompt_embedding", {}).get("restored_vocab_size", local_prompt_shape), dim=0
    )
    local_prompt_width = _last_dim(local_prompt_shape, dim=1)
    local_context_width = _last_dim(local_shapes.get("prefix_context_proj", {}).get("weight", []), dim=0)
    local_prompt_final_norm_scale = local_shapes.get("prefix_prompt_final_norm", {}).get("weight", [])
    local_head_kernel = _torch_weight_as_jax_kernel_shape(
        local_shapes.get("prefix_paligemma_projection", {}).get("weight", [])
    )
    local_head_bias = local_shapes.get("prefix_paligemma_projection", {}).get("bias", [])
    local_encoder_norm_scale = local_shapes.get("prefix_paligemma_encoder_norm", {}).get("weight", [])
    local_encoder_norm_bias = local_shapes.get("prefix_paligemma_encoder_norm", {}).get("bias", [])
    local_pos_embedding = local_shapes.get("prefix_paligemma_pos_embedding", {}).get("", [])

    paligemma_image_width = _last_dim(paligemma_shapes.get("img_embedding_kernel", []), dim=-1)
    paligemma_pos_tokens = _last_dim(paligemma_shapes.get("img_pos_embedding", []), dim=1)
    paligemma_llm_vocab = _last_dim(paligemma_shapes.get("llm_input_embedding", []), dim=0)
    paligemma_llm_width = _last_dim(paligemma_shapes.get("llm_input_embedding", []), dim=1)
    paligemma_final_norm_width = _last_dim(paligemma_shapes.get("llm_final_norm_scale", []), dim=0)

    checks = {
        "image_width": {
            "compatible": local_image_width == paligemma_image_width,
            "local": local_image_width,
            "orbax": paligemma_image_width,
        },
        "prompt_embedding_width": {
            "compatible": local_prompt_width == paligemma_llm_width,
            "local": local_prompt_width,
            "orbax": paligemma_llm_width,
        },
        "prompt_vocab": {
            "compatible": local_prompt_vocab == paligemma_llm_vocab,
            "local": local_prompt_vocab,
            "orbax": paligemma_llm_vocab,
        },
        "prompt_restored_vocab_rows": {
            "compatible": 0 < local_prompt_restored_vocab <= paligemma_llm_vocab,
            "local_restored_rows": local_prompt_restored_vocab,
            "orbax_vocab": paligemma_llm_vocab,
        },
        "context_width": {
            "compatible": local_context_width == paligemma_final_norm_width,
            "local": local_context_width,
            "orbax": paligemma_final_norm_width,
        },
        "prompt_final_norm": {
            "compatible": local_prompt_final_norm_scale == paligemma_shapes.get("llm_final_norm_scale", []),
            "local": local_prompt_final_norm_scale,
            "orbax": paligemma_shapes.get("llm_final_norm_scale", []),
        },
        "image_token_count": {
            "compatible": paligemma_pos_tokens in {0, 32, 256},
            "local_runtime_tokens_are_reported_in_metrics": True,
            "orbax_pos_embedding_tokens": paligemma_pos_tokens,
        },
        "image_head_kernel": {
            "compatible": local_head_kernel == paligemma_shapes.get("img_head_kernel", []),
            "local_kernel_shape_as_jax": local_head_kernel,
            "orbax": paligemma_shapes.get("img_head_kernel", []),
        },
        "image_head_bias": {
            "compatible": local_head_bias == paligemma_shapes.get("img_head_bias", []),
            "local": local_head_bias,
            "orbax": paligemma_shapes.get("img_head_bias", []),
        },
        "image_encoder_norm": {
            "compatible": local_encoder_norm_scale == paligemma_shapes.get("img_encoder_norm_scale", []),
            "local": local_encoder_norm_scale,
            "orbax": paligemma_shapes.get("img_encoder_norm_scale", []),
        },
        "image_encoder_norm_bias": {
            "compatible": local_encoder_norm_bias == paligemma_shapes.get("img_encoder_norm_bias", []),
            "local": local_encoder_norm_bias,
            "orbax": paligemma_shapes.get("img_encoder_norm_bias", []),
        },
        "image_pos_embedding": {
            "compatible": local_pos_embedding == paligemma_shapes.get("img_pos_embedding", []),
            "local": local_pos_embedding,
            "orbax": paligemma_shapes.get("img_pos_embedding", []),
        },
    }
    compatible = all(bool(check["compatible"]) for check in checks.values())
    return {
        "compatible": compatible,
        "reason": "paligemma_prefix_shapes_match" if compatible else "paligemma_prefix_shape_mismatch",
        "checks": checks,
        "paligemma_shapes": paligemma_shapes,
    }


def _orbax_restore_coverage_report(
    *,
    selected_candidate: Any,
    local_shapes: Any,
    executed_llm_paths: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(selected_candidate, dict):
        return {"available": False, "reason": "missing_selected_candidate"}
    params_summary = selected_candidate.get("params_summary", {})
    param_keys = params_summary.get("param_keys", []) if isinstance(params_summary, dict) else []
    if not isinstance(param_keys, list) or not param_keys:
        return {
            "available": False,
            "reason": "missing_orbax_param_keys",
            "params_path": str(selected_candidate.get("params_path", "")),
        }

    fully_supported_keys = _locally_supported_orbax_param_keys(local_shapes=local_shapes)
    local_prompt_restored_rows = (
        _last_dim(local_shapes.get("prefix_prompt_embedding", {}).get("restored_vocab_size", []), dim=0)
        if isinstance(local_shapes, dict)
        else 0
    )
    partially_supported_keys = {
        "PaliGemma.llm.embedder.input_embedding": {
            "reason": "local_prompt_encoder_restores_configured_prefix_rows_only",
            "local_restored_rows": local_prompt_restored_rows,
        }
    }
    fully_restored: list[dict[str, Any]] = []
    partially_restored: list[dict[str, Any]] = []
    not_implemented: list[dict[str, Any]] = []
    for item in param_keys:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", ""))
        entry = _orbax_key_report_entry(item)
        if key == "PaliGemma.llm.embedder.input_embedding" and local_prompt_restored_rows >= _last_dim(
            item.get("shape", []), dim=0
        ):
            fully_restored.append(entry)
            continue
        if key in fully_supported_keys:
            fully_restored.append(entry)
        elif key in partially_supported_keys:
            partial = partially_supported_keys[key]
            partially_restored.append(
                {
                    **entry,
                    "reason": partial["reason"],
                    "local_restored_rows": partial["local_restored_rows"],
                    "orbax_rows": _last_dim(item.get("shape", []), dim=0),
                }
            )
        else:
            not_implemented.append(entry)

    not_implemented_fp32_bytes = sum(int(item.get("estimated_fp32_bytes", 0)) for item in not_implemented)
    not_implemented_fp16_bytes = sum(int(item.get("estimated_fp16_bytes", 0)) for item in not_implemented)
    total = len(fully_restored) + len(partially_restored) + len(not_implemented)
    restored_bank_paths = sorted(
        {
            item.get("llm_path", "")
            for item in fully_restored
            if _is_llm_parameter_bank_key(str(item.get("key", "")))
        }
    )
    executed_llm_paths = executed_llm_paths or set()
    compressed_prefix_executed = "prefix_language_llm_context" in executed_llm_paths
    full_executed_paths = {path for path in executed_llm_paths if path != "prefix_language_llm_context"}
    executed_bank_paths = sorted(set(restored_bank_paths).intersection(full_executed_paths))
    unexecuted_bank_paths = sorted(set(restored_bank_paths).difference(full_executed_paths))
    return {
        "available": True,
        "params_path": str(selected_candidate.get("params_path", "")),
        "total_param_key_count": total,
        "fully_restored_key_count": len(fully_restored),
        "partially_restored_key_count": len(partially_restored),
        "not_implemented_key_count": len(not_implemented),
        "covered_key_count_including_partial": len(fully_restored) + len(partially_restored),
        "coverage_fraction_including_partial": (len(fully_restored) + len(partially_restored)) / total if total else 0.0,
        "fully_restored_keys": fully_restored,
        "partially_restored_keys": partially_restored,
        "not_implemented_by_module": _count_by_module(not_implemented),
        "not_implemented_by_feasibility": _count_by_field(not_implemented, "restore_feasibility"),
        "not_implemented_by_llm_path": _count_by_field(not_implemented, "llm_path"),
        "not_implemented_llm_path_summaries": _summarize_by_field(not_implemented, "llm_path"),
        "not_implemented_estimated_fp32_bytes": not_implemented_fp32_bytes,
        "not_implemented_estimated_fp32_gib": not_implemented_fp32_bytes / (1024**3),
        "not_implemented_estimated_fp16_bytes": not_implemented_fp16_bytes,
        "not_implemented_estimated_fp16_gib": not_implemented_fp16_bytes / (1024**3),
        "not_implemented_restore_feasibility": _aggregate_restore_feasibility(
            fp32_bytes=not_implemented_fp32_bytes,
            fp16_bytes=not_implemented_fp16_bytes,
        ),
        "not_implemented_key_samples": not_implemented[:20],
        "llm_parameter_bank_paths": restored_bank_paths,
        "llm_parameter_bank_executed_paths": executed_bank_paths,
        "llm_parameter_bank_unexecuted_paths": unexecuted_bank_paths,
        "llm_parameter_bank_compressed_executed_paths": ["prefix_language_llm_context"]
        if compressed_prefix_executed and "prefix_language_llm" in restored_bank_paths
        else [],
        "llm_parameter_banks_execute_forward": not unexecuted_bank_paths,
    }


def _orbax_key_report_entry(item: dict[str, Any]) -> dict[str, Any]:
    shape = item.get("shape", [])
    param_count = _shape_numel(shape)
    return {
        "key": str(item.get("key", "")),
        "shape": shape if isinstance(shape, list) else [],
        "module": str(item.get("module", "")),
        "param_count": param_count,
        "estimated_fp32_bytes": param_count * 4,
        "estimated_fp16_bytes": param_count * 2,
        "llm_path": _llm_path_for_orbax_key(str(item.get("key", "")), shape),
        "restore_feasibility": _single_key_restore_feasibility(param_count * 4),
    }


def _shape_numel(shape: Any) -> int:
    if not isinstance(shape, list) or not shape:
        return 0
    total = 1
    for dim in shape:
        if not isinstance(dim, int):
            return 0
        total *= dim
    return total


def _single_key_restore_feasibility(estimated_fp32_bytes: int) -> str:
    if estimated_fp32_bytes == 0:
        return "none"
    gib = estimated_fp32_bytes / (1024**3)
    if gib >= 2.0:
        return "large_single_tensor_requires_explicit_restore"
    if gib >= 0.25:
        return "moderate_single_tensor"
    return "small_or_moderate"


def _aggregate_restore_feasibility(*, fp32_bytes: int, fp16_bytes: int) -> str:
    if fp32_bytes == 0:
        return "none"
    fp32_gib = fp32_bytes / (1024**3)
    fp16_gib = fp16_bytes / (1024**3)
    if fp32_gib >= 8.0 and fp16_gib >= 4.0:
        return "requires_full_llm_sharding_or_quantized_restore"
    if fp16_gib >= 2.0:
        return "requires_explicit_fp16_frozen_restore"
    return "small_or_moderate"


def _orbax_restore_coverage_metrics(report: dict[str, Any]) -> dict[str, float]:
    if report.get("available") is not True:
        return {
            "orbax_restore_coverage_available": 0.0,
            "orbax_restore_coverage_fraction_including_partial": 0.0,
        }
    numeric_keys = [
        "total_param_key_count",
        "fully_restored_key_count",
        "partially_restored_key_count",
        "not_implemented_key_count",
        "covered_key_count_including_partial",
        "coverage_fraction_including_partial",
        "not_implemented_estimated_fp32_bytes",
        "not_implemented_estimated_fp32_gib",
        "not_implemented_estimated_fp16_bytes",
        "not_implemented_estimated_fp16_gib",
    ]
    metrics = {"orbax_restore_coverage_available": 1.0}
    for key in numeric_keys:
        value = report.get(key, 0.0)
        if isinstance(value, int | float):
            metrics[f"orbax_restore_{key}"] = float(value)
    return metrics


def _kai0_alignment_warnings(*, orbax_restore_coverage: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    if orbax_restore_coverage.get("available") is not True:
        warnings.append("orbax_restore_coverage_unavailable")
        return warnings
    if int(orbax_restore_coverage.get("not_implemented_key_count", 0)) > 0:
        warnings.append("orbax_checkpoint_not_fully_restored")
    if int(orbax_restore_coverage.get("partially_restored_key_count", 0)) > 0:
        warnings.append("orbax_checkpoint_has_partial_restores")
    if float(orbax_restore_coverage.get("coverage_fraction_including_partial", 0.0)) < 1.0:
        warnings.append("kai0_alignment_incomplete")
    if orbax_restore_coverage.get("llm_parameter_banks_execute_forward") is False:
        warnings.append("kai0_llm_parameter_banks_not_executed")
    return warnings


def _executed_llm_paths(summary: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    if (
        bool(summary.get("execute_prefix_llm_tokens", False))
        or bool(summary.get("cached_prefix_llm_executed", False))
        or bool(summary.get("on_demand_prefix_llm_executed", False))
    ):
        paths.add("prefix_language_llm")
    if bool(summary.get("execute_prefix_llm_context", False)):
        paths.add("prefix_language_llm_context")
    if bool(summary.get("execute_suffix_llm_parameters", False)):
        paths.add("suffix_action_expert_llm")
    return paths


def _locally_supported_orbax_param_keys(*, local_shapes: Any = None) -> set[str]:
    keys = {
        "action_in_proj.bias",
        "action_in_proj.kernel",
        "action_out_proj.bias",
        "action_out_proj.kernel",
        "time_mlp_in.bias",
        "time_mlp_in.kernel",
        "time_mlp_out.bias",
        "time_mlp_out.kernel",
        "PaliGemma.img.Transformer.encoder_norm.bias",
        "PaliGemma.img.Transformer.encoder_norm.scale",
        "PaliGemma.img.Transformer.encoderblock.LayerNorm_0.bias",
        "PaliGemma.img.Transformer.encoderblock.LayerNorm_0.scale",
        "PaliGemma.img.Transformer.encoderblock.LayerNorm_1.bias",
        "PaliGemma.img.Transformer.encoderblock.LayerNorm_1.scale",
        "PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_0.bias",
        "PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_0.kernel",
        "PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_1.bias",
        "PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_1.kernel",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.key.bias",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.key.kernel",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.out.bias",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.out.kernel",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.query.bias",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.query.kernel",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.value.bias",
        "PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.value.kernel",
        "PaliGemma.img.embedding.bias",
        "PaliGemma.img.embedding.kernel",
        "PaliGemma.img.head.bias",
        "PaliGemma.img.head.kernel",
        "PaliGemma.img.pos_embedding",
        "PaliGemma.llm.final_norm.scale",
    }
    if isinstance(local_shapes, dict) and "prefix_llm_parameter_bank" in local_shapes:
        keys.update(
            {
                "PaliGemma.llm.layers.attn.attn_vec_einsum.w",
                "PaliGemma.llm.layers.attn.kv_einsum.w",
                "PaliGemma.llm.layers.attn.q_einsum.w",
                "PaliGemma.llm.layers.mlp.gating_einsum",
                "PaliGemma.llm.layers.mlp.linear",
                "PaliGemma.llm.layers.pre_attention_norm.scale",
                "PaliGemma.llm.layers.pre_ffw_norm.scale",
            }
        )
    if isinstance(local_shapes, dict) and "suffix_llm_parameter_bank" in local_shapes:
        keys.update(
            {
                "PaliGemma.llm.final_norm_1.Dense_0.bias",
                "PaliGemma.llm.final_norm_1.Dense_0.kernel",
                "PaliGemma.llm.layers.attn.attn_vec_einsum_1.w",
                "PaliGemma.llm.layers.attn.kv_einsum_1.w",
                "PaliGemma.llm.layers.attn.q_einsum_1.w",
                "PaliGemma.llm.layers.mlp_1.gating_einsum",
                "PaliGemma.llm.layers.mlp_1.linear",
                "PaliGemma.llm.layers.pre_attention_norm_1.Dense_0.bias",
                "PaliGemma.llm.layers.pre_attention_norm_1.Dense_0.kernel",
                "PaliGemma.llm.layers.pre_ffw_norm_1.Dense_0.bias",
                "PaliGemma.llm.layers.pre_ffw_norm_1.Dense_0.kernel",
            }
        )
    return keys


def _is_llm_parameter_bank_key(key: str) -> bool:
    return (
        key.startswith("PaliGemma.llm.layers.")
        or key.startswith("PaliGemma.llm.final_norm_1.")
    )


def _count_by_module(items: list[dict[str, Any]]) -> dict[str, int]:
    return _count_by_field(items, "module")


def _count_by_field(items: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        value = str(item.get(field, ""))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _summarize_by_field(items: list[dict[str, Any]], field: str) -> dict[str, dict[str, float]]:
    summaries: dict[str, dict[str, float]] = {}
    for item in items:
        value = str(item.get(field, ""))
        summary = summaries.setdefault(
            value,
            {
                "key_count": 0.0,
                "param_count": 0.0,
                "estimated_fp32_bytes": 0.0,
                "estimated_fp16_bytes": 0.0,
            },
        )
        summary["key_count"] += 1.0
        summary["param_count"] += float(item.get("param_count", 0))
        summary["estimated_fp32_bytes"] += float(item.get("estimated_fp32_bytes", 0))
        summary["estimated_fp16_bytes"] += float(item.get("estimated_fp16_bytes", 0))
    for summary in summaries.values():
        summary["estimated_fp32_gib"] = summary["estimated_fp32_bytes"] / (1024**3)
        summary["estimated_fp16_gib"] = summary["estimated_fp16_bytes"] / (1024**3)
    return dict(sorted(summaries.items()))


def _llm_path_for_orbax_key(key: str, shape: Any) -> str:
    if ".llm." not in key:
        return "non_llm"
    if "_1" in key or ".mlp_1." in key or _shape_contains_dim(shape, 1024):
        return "suffix_action_expert_llm"
    if _shape_contains_dim(shape, 2048) or ".final_norm." in key:
        return "prefix_language_llm"
    return "llm_other"


def _shape_contains_dim(shape: Any, dim: int) -> bool:
    return isinstance(shape, list) and dim in shape


def _last_dim(shape: Any, *, dim: int) -> int:
    if not isinstance(shape, list) or not shape:
        return 0
    try:
        return int(shape[dim])
    except (IndexError, TypeError, ValueError):
        return 0


def _torch_weight_as_jax_kernel_shape(weight_shape: Any) -> list[int]:
    if not isinstance(weight_shape, list):
        return []
    if len(weight_shape) == 2:
        return [weight_shape[1], weight_shape[0]]
    return weight_shape


def _json_safe(payload: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, bool | int | float | str) or value is None:
            safe[key] = value
        elif isinstance(value, list | tuple):
            safe[key] = list(value)
        elif isinstance(value, dict):
            safe[key] = _json_safe(value)
        else:
            safe[key] = str(value)
    return safe


def _append_metrics_line(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def _real_dataset_adapter(profile: Kai0TrainProfile, plan: dict[str, Any]) -> BaseAdapter:
    if profile.data.format.startswith("lerobot"):
        return LeRobotAdapter(
            max_episodes=int(plan["max_episodes"]) if plan["max_episodes"] is not None else None,
            max_steps=int(plan["max_steps"]) if plan["max_steps"] is not None else None,
            image_height=int(plan["image_height"]),
            image_width=int(plan["image_width"]),
            action_horizon=profile.model.action_horizon,
            action_dim=profile.action.action_dim,
            action_representation=profile.action.representation,
            control_mode=profile.action.control_mode,
            robot_family=profile.data.robot_family,
            task_family=profile.data.task_family,
            dataset_id=profile.data.dataset_id or profile.config_name,
            prompt=profile.data.default_prompt,
            fps=profile.data.fps,
            image_map=profile.data.image_map,
            label_source=profile.action.label_source,
            use_next_state_as_action=profile.action.use_next_state_as_action,
            use_delta_joint_actions=profile.action.use_delta_joint_actions,
            load_video_data=plan["max_episodes"] is not None or plan["max_steps"] is not None,
        )
    raise NotImplementedError(f"Kai0 in-process runner does not support real dataset format: {profile.data.format}")


def _print_training_progress(event: dict[str, Any]) -> None:
    print(
        "Kai0 train "
        f"step={event['step']}/{event['num_steps']} "
        f"loss={event['loss']:.6f} "
        f"loss_delta={event['loss_delta']:.6f} "
        f"steps_per_second={event['steps_per_second']:.2f}",
        flush=True,
    )
