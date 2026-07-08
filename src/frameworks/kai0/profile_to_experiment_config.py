"""Kai0 profile conversion to shared train payloads."""

from __future__ import annotations

from typing import Any

from frameworks.kai0.in_process_training import build_in_process_training_plan
from frameworks.kai0.train_profile_schema import Kai0TrainProfile
from robo_train.schema.dataset_manifest import DatasetManifest
from robo_train.schema.experiment_config import DatasetConfig, ExperimentConfig, PolicyConfig, TrainerConfig
from robo_train.schema.model_family_training_profile import TrainingProfile


def build_experiment_config(
    profile: Kai0TrainProfile,
    *,
    exp_name: str | None = None,
    batch_size: int | None = None,
    num_train_steps: int | None = None,
    num_workers: int | None = None,
) -> ExperimentConfig:
    """Convert a Kai0 layered profile into the framework ExperimentConfig."""
    manifest = DatasetManifest(
        dataset_id=profile.data.dataset_id or f"kai0_{profile.config_name}",
        name=profile.profile.task,
        source_framework="kai0",
        source_uri=profile.data.dataset_path,
        task_families=[profile.data.task_family],
        robot_families=[profile.data.robot_family],
        splits={"train": 1.0},
        stats_path=profile.data.norm_stats_path,
        metadata={
            "dataset_type": profile.data.dataset_type,
            "prompt": profile.data.default_prompt,
            "image_map": profile.data.image_map,
            "required_subdir": profile.data.required_subdir,
            "format": profile.data.format,
            "state_dim": profile.data.state_dim,
            "fps": profile.data.fps,
            "supported_frameworks": profile.data.supported_frameworks,
            "preprocessors": profile.data.preprocessors,
        },
    )
    train_kwargs = _train_kwargs(profile, num_train_steps=num_train_steps, num_workers=num_workers)
    return ExperimentConfig(
        experiment_id=exp_name or profile.run_name,
        datasets=[DatasetConfig(manifest=manifest, split="train")],
        policy=PolicyConfig(
            policy_type=profile.model.policy_type,
            latent_dim=profile.model.latent_dim,
            action_horizon=profile.model.action_horizon,
            action_dim=profile.action.action_dim,
            pretrained_checkpoint=profile.checkpoint.params_path,
            kwargs={
                "family": profile.model.family,
                "head": profile.model.head,
                "prompt": profile.data.default_prompt,
                "image_map": profile.data.image_map,
                "max_action_dim": profile.model.max_action_dim,
                "max_state_dim": profile.model.max_state_dim,
                "max_token_len": profile.model.max_token_len,
                "prompt_vocab_size": profile.model.prompt_vocab_size,
                "prompt_restored_vocab_size": profile.model.prompt_restored_vocab_size,
                "prompt_fallback_bucket_count": profile.model.prompt_fallback_bucket_count,
                "freeze_prompt_embedding": profile.model.freeze_prompt_embedding,
                "prompt_tokenizer_backend": profile.model.prompt_tokenizer_backend,
                "prompt_sentencepiece_model_path": profile.model.prompt_sentencepiece_model_path or "",
                "prefix_hidden_dim": profile.model.prefix_hidden_dim,
                "action_expert_hidden_dim": profile.model.action_expert_hidden_dim,
                "time_embedding_dim": profile.model.time_embedding_dim,
                "restore_prefix_llm_parameters": profile.model.restore_prefix_llm_parameters,
                "restore_suffix_llm_parameters": profile.model.restore_suffix_llm_parameters,
                "execute_prefix_llm_tokens": profile.model.execute_prefix_llm_tokens,
                "execute_prefix_llm_context": profile.model.execute_prefix_llm_context,
                "execute_suffix_llm_parameters": profile.model.execute_suffix_llm_parameters,
                "cache_prefix_context": profile.model.cache_prefix_context,
                "freeze_prefix_encoder": profile.model.freeze_prefix_encoder,
                "max_cached_prefix_windows": profile.model.max_cached_prefix_windows,
                "prefix_cache_sample_count": profile.model.prefix_cache_sample_count,
                "eval_window_count": profile.model.eval_window_count,
                "image_resolution": list(profile.model.image_resolution),
                "vision_encoder_backend": profile.model.vision_encoder_backend,
                "language_encoder_backend": profile.model.language_encoder_backend,
                "actual_action_dim": profile.action.action_dim,
                "actual_state_dim": profile.data.state_dim,
                "discrete_state_input": True,
                "flow_time_beta_alpha": 1.5,
                "flow_time_beta_beta": 1.0,
            },
        ),
        training_profile=TrainingProfile.default_vla(embodiment_profile=profile.data.robot_family),
        trainer=TrainerConfig(
            algorithm=profile.train.algorithm,
            max_epochs=1,
            batch_size=batch_size or profile.train.batch_size,
            learning_rate=profile.train.learning_rate,
            kwargs=train_kwargs,
        ),
        tags=["kai0-compatible", profile.model.family, profile.launcher.type],
        notes=profile.profile.description,
    )


def build_launch_payload(
    profile: Kai0TrainProfile,
    *,
    exp_name: str | None = None,
    batch_size: int | None = None,
    num_train_steps: int | None = None,
    num_workers: int | None = None,
    dry_run: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a JSON-friendly launch payload for dry-runs and wrappers."""
    experiment = build_experiment_config(
        profile,
        exp_name=exp_name,
        batch_size=batch_size,
        num_train_steps=num_train_steps,
        num_workers=num_workers,
    )
    profile_payload = profile.model_dump(mode="json")
    profile_payload.update(
        {
            "config_name": profile.config_name,
            "script_name": profile.script_name,
            "run_name": profile.run_name,
        }
    )
    return {
        "dry_run": dry_run,
        "profile": profile_payload,
        "launcher": profile.launcher.model_dump(mode="json"),
        "env": profile.env,
        "experiment": experiment.model_dump(mode="json"),
        "checks": {
            "dataset_path": profile.data.dataset_path,
            "required_subdir": profile.data.required_subdir,
            "checkpoint": profile.checkpoint.params_path,
            "depends_on_backend_source": False,
        },
        "training": build_in_process_training_plan(
            profile,
            exp_name=exp_name,
            batch_size=batch_size,
            num_train_steps=num_train_steps,
            num_workers=num_workers,
            output_root=kwargs.get("output_root"),
            synthetic_episodes=kwargs.get("synthetic_episodes"),
            data_source=kwargs.get("data_source"),
            max_episodes=kwargs.get("max_episodes"),
            max_steps=kwargs.get("max_steps"),
            image_height=kwargs.get("image_height"),
            image_width=kwargs.get("image_width"),
        ),
    }


def _train_kwargs(
    profile: Kai0TrainProfile,
    *,
    num_train_steps: int | None = None,
    num_workers: int | None = None,
) -> dict[str, Any]:
    return {
        "num_train_steps": num_train_steps or profile.train.num_train_steps,
        "num_workers": profile.train.num_workers if num_workers is None else num_workers,
        "learning_rate": profile.train.learning_rate,
        "lr_schedule": profile.train.lr_schedule,
        "lr_warmup_steps": profile.train.lr_warmup_steps,
        "lr_decay_steps": profile.train.lr_decay_steps,
        "lr_decay_lr": profile.train.lr_decay_lr,
        "adamw_beta1": profile.train.adamw_beta1,
        "adamw_beta2": profile.train.adamw_beta2,
        "adamw_eps": profile.train.adamw_eps,
        "adamw_weight_decay": profile.train.adamw_weight_decay,
        "clip_gradient_norm": profile.train.clip_gradient_norm,
        "log_interval": profile.train.log_interval,
        "save_interval": profile.train.save_interval,
        "keep_period": profile.train.keep_period,
        "save_checkpoints": profile.train.save_checkpoints,
        "fsdp_devices": profile.train.fsdp_devices,
        "overwrite": profile.train.overwrite,
        "resume": profile.train.resume,
        "wandb_enabled": profile.train.wandb_enabled,
        "action": profile.action.model_dump(mode="json"),
    }
