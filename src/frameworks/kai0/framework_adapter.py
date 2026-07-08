"""Kai0 framework plugin."""

from __future__ import annotations

from typing import Any

from frameworks.kai0.in_process_training import run_in_process_training
from frameworks.kai0.profile_to_experiment_config import build_experiment_config, build_launch_payload
from frameworks.kai0.train_profile_loader import list_train_profiles, load_train_profile
from frameworks.kai0.train_profile_schema import Kai0TrainProfile
from frameworks.framework_plugin_registry import FRAMEWORK_REGISTRY
from robo_train.schema.experiment_config import ExperimentConfig


class Kai0FrameworkPlugin:
    """Framework plugin for Kai0-compatible in-process training."""

    name = "kai0"

    def list_profiles(self) -> list[str]:
        return list_train_profiles()

    def load_profile(self, name_or_script: str) -> Kai0TrainProfile:
        return load_train_profile(name_or_script)

    def to_experiment_config(
        self,
        profile: Any,
        *,
        exp_name: str | None = None,
        batch_size: int | None = None,
        num_train_steps: int | None = None,
        num_workers: int | None = None,
    ) -> ExperimentConfig:
        return build_experiment_config(
            profile,
            exp_name=exp_name,
            batch_size=batch_size,
            num_train_steps=num_train_steps,
            num_workers=num_workers,
        )

    def build_launch_payload(
        self,
        profile: Any,
        *,
        exp_name: str | None = None,
        batch_size: int | None = None,
        num_train_steps: int | None = None,
        num_workers: int | None = None,
        dry_run: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        profile = _profile_with_model_backend_options(profile, kwargs)
        payload = build_launch_payload(
            profile,
            exp_name=exp_name,
            batch_size=batch_size,
            num_train_steps=num_train_steps,
            num_workers=num_workers,
            dry_run=dry_run,
            **kwargs,
        )
        return payload

    def run_training(
        self,
        profile: Any,
        *,
        exp_name: str | None = None,
        batch_size: int | None = None,
        num_train_steps: int | None = None,
        num_workers: int | None = None,
        **kwargs: Any,
    ) -> int:
        profile = _profile_with_model_backend_options(profile, kwargs)
        return run_in_process_training(
            profile,
            exp_name=exp_name,
            batch_size=batch_size,
            num_train_steps=num_train_steps,
            num_workers=num_workers,
            output_root=kwargs.get("output_root"),
            synthetic_episodes=kwargs.get("synthetic_episodes"),
            seed=kwargs.get("seed"),
            data_source=kwargs.get("data_source"),
            max_episodes=kwargs.get("max_episodes"),
            max_steps=kwargs.get("max_steps"),
            image_height=kwargs.get("image_height"),
            image_width=kwargs.get("image_width"),
        )


def _profile_with_model_backend_options(profile: Any, kwargs: dict[str, Any]) -> Any:
    train_bool_option_keys = {
        "save_checkpoints",
    }
    train_float_option_keys = {
        "learning_rate",
        "lr_decay_lr",
        "adamw_beta1",
        "adamw_beta2",
        "adamw_eps",
        "adamw_weight_decay",
        "clip_gradient_norm",
    }
    train_int_option_keys = {
        "lr_warmup_steps",
        "lr_decay_steps",
    }
    train_str_option_keys = {
        "lr_schedule",
    }
    model_int_option_keys = {
        "max_cached_prefix_windows",
        "prefix_cache_sample_count",
        "eval_window_count",
    }
    model_option_keys = {
        "freeze_prompt_embedding",
        "restore_prefix_llm_parameters",
        "restore_suffix_llm_parameters",
        "execute_prefix_llm_tokens",
        "execute_prefix_llm_context",
        "execute_suffix_llm_parameters",
        "cache_prefix_context",
        "freeze_prefix_encoder",
    }
    requested_model_keys = model_option_keys.intersection(kwargs)
    requested_model_int_keys = model_int_option_keys.intersection(kwargs)
    requested_train_bool_keys = train_bool_option_keys.intersection(kwargs)
    requested_train_float_keys = train_float_option_keys.intersection(kwargs)
    requested_train_int_keys = train_int_option_keys.intersection(kwargs)
    requested_train_str_keys = train_str_option_keys.intersection(kwargs)
    restore_full_prompt_embedding = _parse_bool_backend_option(kwargs["restore_full_prompt_embedding"]) if "restore_full_prompt_embedding" in kwargs else False
    if (
        not requested_model_keys
        and not requested_model_int_keys
        and not requested_train_bool_keys
        and not requested_train_float_keys
        and not requested_train_int_keys
        and not requested_train_str_keys
        and not restore_full_prompt_embedding
    ):
        return profile
    if not hasattr(profile, "model_copy"):
        return profile
    profile_updates: dict[str, Any] = {}
    model = getattr(profile, "model", None)
    if (requested_model_keys or requested_model_int_keys or restore_full_prompt_embedding) and model is not None and hasattr(model, "model_copy"):
        model_updates = {key: _parse_bool_backend_option(kwargs[key]) for key in requested_model_keys}
        model_updates.update({key: int(kwargs[key]) for key in requested_model_int_keys})
        if restore_full_prompt_embedding:
            model_updates["prompt_restored_vocab_size"] = int(model.prompt_vocab_size)
            if "freeze_prompt_embedding" not in requested_model_keys:
                model_updates["freeze_prompt_embedding"] = True
        profile_updates["model"] = model.model_copy(update=model_updates)
    train = getattr(profile, "train", None)
    if (
        requested_train_bool_keys
        or requested_train_float_keys
        or requested_train_int_keys
        or requested_train_str_keys
    ) and train is not None and hasattr(train, "model_copy"):
        train_updates: dict[str, Any] = {key: _parse_bool_backend_option(kwargs[key]) for key in requested_train_bool_keys}
        train_updates.update({key: float(kwargs[key]) for key in requested_train_float_keys})
        train_updates.update({key: int(kwargs[key]) for key in requested_train_int_keys})
        train_updates.update({key: str(kwargs[key]) for key in requested_train_str_keys})
        profile_updates["train"] = train.model_copy(update=train_updates)
    if not profile_updates:
        return profile
    return profile.model_copy(update=profile_updates)


def _parse_bool_backend_option(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"invalid boolean backend option: {value}")


KAI0_PLUGIN = FRAMEWORK_REGISTRY.register(Kai0FrameworkPlugin())
