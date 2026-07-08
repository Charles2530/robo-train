"""PyTorch behavior cloning trainer for in-process policy training."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from robo_train.data.processors.episode_processor_pipeline import EpisodeProcessorPipeline
from robo_train.data.adapters.lerobot_adapter import read_video_window
from robo_train.schema.episode import Episode
from robo_train.schema.sensor_stream import StreamData
from robo_train.schema.experiment_config import ExperimentConfig
from robo_train.training.models.pi05_flow import Pi05FlowMatchingActionPolicy


ProgressCallback = Callable[[dict[str, Any]], None]
CheckpointCallback = Callable[[int, dict[str, Any], nn.Module, torch.optim.Optimizer], None]


@dataclass
class _WindowEpisodeArrays:
    state: np.ndarray
    action: np.ndarray
    images: list[np.ndarray | StreamData]
    prompt: str
    max_start: int


@dataclass
class _LazyWindowData:
    episodes: list[_WindowEpisodeArrays]
    offsets: np.ndarray
    prompt_tokens: torch.Tensor
    prompt_mask: torch.Tensor
    target: torch.Tensor
    total_windows: int
    history_window: int
    action_horizon: int
    camera_count: int
    image_height: int
    image_width: int
    image_channels: int
    state_dim: int
    action_dim: int


def _pad_last_dim(tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
    if tensor.shape[-1] == target_dim:
        return tensor
    pad_shape = (*tensor.shape[:-1], target_dim - tensor.shape[-1])
    padding = tensor.new_zeros(pad_shape)
    return torch.cat([tensor, padding], dim=-1)


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def _stage_log(message: str) -> None:
    if os.environ.get("ROBO_TRAIN_STAGE_LOGS") == "1":
        print(message, flush=True)


def _loaded_tensor_summaries(state: Mapping[str, torch.Tensor]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for key in sorted(state):
        source = state[key].detach()
        sample_limit = 1_000_000
        sampled = source.numel() > sample_limit
        tensor = source.reshape(-1)[:sample_limit].float().cpu() if sampled else source.float().cpu()
        summaries.append(
            {
                "key": key,
                "category": _pretrained_key_category(key),
                "shape": list(source.shape),
                "numel": int(source.numel()),
                "summary_sampled": sampled,
                "summary_sample_size": int(tensor.numel()),
                "mean": float(tensor.mean()) if tensor.numel() else 0.0,
                "abs_mean": float(tensor.abs().mean()) if tensor.numel() else 0.0,
                "l2_norm": float(torch.linalg.vector_norm(tensor)) if tensor.numel() else 0.0,
                "finite": bool(torch.isfinite(tensor).all()),
            }
        )
    return summaries


def _pretrained_key_category(key: str) -> str:
    if key.startswith("prefix_encoder.image_encoder."):
        return "paligemma_vision"
    if key.startswith("prefix_encoder.prefix_llm."):
        return "paligemma_prefix_llm_parameter_bank"
    if key.startswith("prefix_encoder.prompt_encoder."):
        return "paligemma_prompt"
    if key.startswith("action_expert.suffix_llm."):
        return "paligemma_suffix_llm_parameter_bank"
    if key.startswith("action_expert."):
        return "action_expert_projection"
    return "other"


def _deep_update_mapping(target: dict[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(target.get(str(key)), dict):
            _deep_update_mapping(target[str(key)], value)
        else:
            target[str(key)] = value
    return target


def _model_shape_summary(model: nn.Module) -> dict[str, dict[str, list[int]]]:
    projection_prefixes = {
        "action_expert.action_in_proj.0.": "action_in_proj",
        "action_expert.time_mlp_in.0.": "time_mlp_in",
        "action_expert.time_mlp_out.0.": "time_mlp_out",
        "action_expert.action_out_proj.0.": "action_out_proj",
        "action_expert.action_out_proj.3.": "action_out_proj_hidden",
        "action_expert.action_out_proj.5.": "action_out_proj_final",
        "action_expert.action_in_proj.": "action_in_proj",
        "action_expert.time_mlp_in.": "time_mlp_in",
        "action_expert.time_mlp_out.": "time_mlp_out",
        "action_expert.action_out_proj.": "action_out_proj",
        "action_expert.suffix_llm.": "suffix_llm_parameter_bank",
        "prefix_encoder.prefix_llm.": "prefix_llm_parameter_bank",
        "prefix_encoder.image_encoder.patch_encoder.2.": "prefix_image_patch_out",
        "prefix_encoder.image_encoder.pos_embedding": "prefix_paligemma_pos_embedding",
        "prefix_encoder.image_encoder.prefix_projection.0.": "prefix_paligemma_encoder_norm",
        "prefix_encoder.image_encoder.patch_embedding.": "prefix_paligemma_patch_embedding",
        "prefix_encoder.image_encoder.prefix_projection.1.": "prefix_paligemma_projection",
        "prefix_encoder.image_encoder.transformer.": "prefix_paligemma_transformer",
        "prefix_encoder.prompt_encoder.token_embedding.": "prefix_prompt_embedding",
        "prefix_encoder.prompt_encoder.final_norm.": "prefix_prompt_final_norm",
        "prefix_encoder.state_encoder.0.": "prefix_state_proj",
        "prefix_encoder.context_encoder.0.": "prefix_context_proj",
    }
    summary: dict[str, dict[str, list[int]]] = {}
    for key, tensor in model.state_dict().items():
        for prefix, module_name in projection_prefixes.items():
            if key.startswith(prefix):
                summary.setdefault(module_name, {})[key.removeprefix(prefix)] = list(tensor.shape)
    prefix_encoder = getattr(model, "prefix_encoder", None)
    prompt_encoder = getattr(prefix_encoder, "prompt_encoder", None)
    if prompt_encoder is not None:
        prompt_summary = summary.setdefault("prefix_prompt_embedding", {})
        if hasattr(prompt_encoder, "vocab_size"):
            prompt_summary["vocab_size"] = [int(prompt_encoder.vocab_size)]
        if hasattr(prompt_encoder, "restored_vocab_size"):
            prompt_summary["restored_vocab_size"] = [int(prompt_encoder.restored_vocab_size)]
        if hasattr(prompt_encoder, "fallback_bucket_count"):
            prompt_summary["fallback_bucket_count"] = [int(prompt_encoder.fallback_bucket_count)]
        if hasattr(prompt_encoder, "freeze_embedding"):
            prompt_summary["freeze_embedding"] = [int(bool(prompt_encoder.freeze_embedding))]
        if hasattr(prompt_encoder, "token_embedding"):
            prompt_summary["trainable"] = [int(prompt_encoder.token_embedding.weight.requires_grad)]
    return summary


class ActionMLP(nn.Module):
    """Small trainable policy head for behavior cloning smoke/full-path runs."""

    def __init__(self, input_dim: int, hidden_dim: int, action_horizon: int, action_dim: int) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output = self.net(features)
        return output.reshape(features.shape[0], self.action_horizon, self.action_dim)


class VisionStateActionPolicy(nn.Module):
    """Compact multi-camera vision/state action policy."""

    def __init__(
        self,
        *,
        state_dim: int,
        camera_count: int,
        hidden_dim: int,
        action_horizon: int,
        action_dim: int,
    ) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.camera_count = camera_count
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        vision_dim = 32
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + camera_count * vision_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        )

    def forward(self, state: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        state_features = self.state_encoder(state.reshape(state.shape[0], -1))
        if self.camera_count:
            batch, cameras, steps, height, width, channels = images.shape
            image_batch = images.reshape(batch * cameras * steps, height, width, channels).permute(0, 3, 1, 2)
            encoded = self.vision_encoder(image_batch)
            vision_features = encoded.reshape(batch, cameras, steps, -1).mean(dim=2).reshape(batch, -1)
        else:
            vision_features = state_features.new_zeros((state.shape[0], 0))
        output = self.head(torch.cat([state_features, vision_features], dim=1))
        return output.reshape(state.shape[0], self.action_horizon, self.action_dim)


class TorchBehaviorCloningTrainer:
    """Train a policy with real gradient updates over processed robot episodes."""

    def __init__(
        self,
        *,
        processor: EpisodeProcessorPipeline,
        episodes: list[Episode],
        experiment: ExperimentConfig,
        device: str | None = None,
    ) -> None:
        self.processor = processor
        self.episodes = episodes
        self.experiment = experiment
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: nn.Module | None = None

    def train(
        self,
        *,
        num_steps: int,
        log_interval: int,
        learning_rate: float,
        progress_callback: ProgressCallback | None = None,
        checkpoint_callback: CheckpointCallback | None = None,
        save_interval: int | None = None,
        resume_checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run optimizer-backed behavior cloning and return training metrics."""
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        if log_interval < 1:
            raise ValueError("log_interval must be positive")
        if save_interval is not None and save_interval < 1:
            raise ValueError("save_interval must be positive when provided")

        if self.experiment.policy.policy_type == "torch_pi05_flow" and bool(
            self.experiment.policy.kwargs.get("lazy_window_training", True)
        ):
            return self._train_with_lazy_cached_prefix(
                num_steps=num_steps,
                log_interval=log_interval,
                learning_rate=learning_rate,
                progress_callback=progress_callback,
                checkpoint_callback=checkpoint_callback,
                save_interval=save_interval,
                resume_checkpoint=resume_checkpoint,
            )

        _stage_log("[robo-train] train: fitting processors")
        self.processor.fit(self.episodes)
        _stage_log("[robo-train] train: building training tensors")
        state, images, prompt_tokens, prompt_mask, target = self._training_tensors()
        _stage_log(
            "[robo-train] train: tensors ready "
            f"state={tuple(state.shape)} images={tuple(images.shape)} target={tuple(target.shape)}"
        )
        state, target, original_state_dim, original_action_dim = self._pad_pi05_tensors(state, target)
        _stage_log("[robo-train] train: building model")
        model = self._build_model(state=state, images=images, prompt_tokens=prompt_tokens, target=target).to(self.device)
        _stage_log("[robo-train] train: model ready on device")
        start_step = 0
        resume_path: Path | None = Path(resume_checkpoint) if resume_checkpoint is not None else None
        _stage_log("[robo-train] train: loading pretrained checkpoint")
        pretrained_info = (
            self._load_pretrained_checkpoint(model)
            if resume_path is None
            else {
                "pretrained_checkpoint_requested": bool(self.experiment.policy.pretrained_checkpoint),
                "pretrained_checkpoint_status": "skipped_for_resume",
                "pretrained_checkpoint_path": self.experiment.policy.pretrained_checkpoint or "",
                "pretrained_checkpoint_file": "",
                "pretrained_checkpoint_loaded": False,
                "pretrained_loaded_key_count": 0,
                "pretrained_total_key_count": len(model.state_dict()),
                "pretrained_incompatible_key_count": 0,
                "pretrained_unmatched_key_count": 0,
            }
        )
        _stage_log("[robo-train] train: pretrained checkpoint stage complete")
        cache_prefix_context = bool(self.experiment.policy.kwargs.get("cache_prefix_context", False))
        freeze_prefix_encoder = bool(self.experiment.policy.kwargs.get("freeze_prefix_encoder", False))
        cached_prefix_context: torch.Tensor | None = None
        prefix_encoder_frozen_for_cache = False
        if freeze_prefix_encoder and isinstance(model, Pi05FlowMatchingActionPolicy):
            for parameter in model.prefix_encoder.parameters():
                parameter.requires_grad = False
        if cache_prefix_context and isinstance(model, Pi05FlowMatchingActionPolicy):
            _stage_log("[robo-train] train: caching prefix context")
            cached_prefix_context = self._cache_prefix_context(
                model,
                state=state,
                images=images,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
            )
            prefix_encoder_frozen_for_cache = True
            _stage_log(
                "[robo-train] train: cached prefix context ready "
                f"shape={tuple(cached_prefix_context.shape)}"
            )
        model = self._maybe_wrap_data_parallel(model)
        _stage_log("[robo-train] train: data parallel stage complete")
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = self._build_optimizer(trainable_parameters, learning_rate)
        resume_metrics: dict[str, Any] = {}
        if resume_path is not None:
            start_step, resume_metrics = self._load_checkpoint(resume_path, model=model, optimizer=optimizer)
            if start_step > num_steps:
                raise ValueError(f"resume checkpoint step {start_step} is greater than requested num_steps {num_steps}")
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.experiment.seed)
        eval_generator = torch.Generator(device=self.device)
        eval_generator.manual_seed(self.experiment.seed + 10_000)
        eval_noise, eval_time = self._sample_flow_inputs(target, generator=eval_generator)
        batch_size = min(int(self.experiment.trainer.batch_size), int(target.shape[0]))
        _stage_log("[robo-train] train: running initial eval")
        initial_eval_loss = float(
            resume_metrics.get(
                "initial_eval_loss",
                self._eval_loss(
                    model,
                    state,
                    images,
                    prompt_tokens,
                    prompt_mask,
                    target,
                    eval_noise,
                    eval_time,
                    prefix_context=cached_prefix_context,
                ),
            )
        )
        _stage_log(f"[robo-train] train: initial eval loss={initial_eval_loss:.6f}")
        resume_eval_loss = self._eval_loss(
            model,
            state,
            images,
            prompt_tokens,
            prompt_mask,
            target,
            eval_noise,
            eval_time,
            prefix_context=cached_prefix_context,
        )

        started_at = time.perf_counter()
        last_metrics: dict[str, Any] = {}
        progress: list[dict[str, Any]] = []
        for step in range(start_step + 1, num_steps + 1):
            current_lr = self._set_optimizer_learning_rate(optimizer, step, learning_rate)
            _stage_log(f"[robo-train] train: step {step} start")
            indices = torch.randint(0, target.shape[0], (batch_size,), generator=generator, device=self.device)
            noise, time_steps = self._sample_flow_inputs(target[indices], generator=generator)
            batch_prefix_context = cached_prefix_context[indices] if cached_prefix_context is not None else None
            optimizer.zero_grad(set_to_none=True)
            action_loss = self._flow_loss(
                model,
                state[indices],
                images[indices],
                prompt_tokens[indices],
                prompt_mask[indices],
                target[indices],
                noise,
                time_steps,
                prefix_context=batch_prefix_context,
            )
            trainable_params = [param for param in model.parameters() if param.requires_grad]
            l2_loss = torch.stack([param.square().mean() for param in trainable_params]).mean()
            loss = action_loss + 1e-6 * l2_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self._clip_gradient_norm())
            optimizer.step()
            _stage_log(f"[robo-train] train: step {step} optimizer step complete")

            train_batch_loss = float(loss.detach().cpu())
            last_metrics = {
                "step": step,
                "episodes": len(self.episodes),
                "batch_size": batch_size,
                "train_batch_loss": train_batch_loss,
                "action_loss": float(action_loss.detach().cpu()),
                "regularization_loss": float(l2_loss.detach().cpu()),
                "grad_norm": float(grad_norm.detach().cpu() if isinstance(grad_norm, torch.Tensor) else grad_norm),
                "learning_rate": current_lr,
                "initial_eval_loss": initial_eval_loss,
                "resume_eval_loss": resume_eval_loss,
            }
            if step == 1 or step == num_steps or step % log_interval == 0:
                eval_loss = self._eval_loss(
                    model,
                    state,
                    images,
                    prompt_tokens,
                    prompt_mask,
                    target,
                    eval_noise,
                    eval_time,
                    prefix_context=cached_prefix_context,
                )
                last_metrics["loss"] = eval_loss
                last_metrics["eval_loss"] = eval_loss
                elapsed = time.perf_counter() - started_at
                event = {
                    **last_metrics,
                    "num_steps": num_steps,
                    "elapsed_seconds": elapsed,
                    "steps_per_second": step / elapsed if elapsed > 0 else 0.0,
                    "loss_delta": initial_eval_loss - eval_loss,
                }
                progress.append(event)
                if progress_callback is not None:
                    progress_callback(event)
            if checkpoint_callback is not None and (
                step == num_steps or (save_interval is not None and step % save_interval == 0)
            ):
                checkpoint_callback(step, {**last_metrics, "num_steps": num_steps}, model, optimizer)

        self.model = model
        elapsed = time.perf_counter() - started_at
        final_loss = self._eval_loss(
            model,
            state,
            images,
            prompt_tokens,
            prompt_mask,
            target,
            eval_noise,
            eval_time,
            prefix_context=cached_prefix_context,
        )
        if not last_metrics:
            last_metrics = {
                "step": start_step,
                "episodes": len(self.episodes),
                "batch_size": batch_size,
                "train_batch_loss": resume_eval_loss,
                "action_loss": resume_eval_loss,
                "regularization_loss": 0.0,
                "grad_norm": 0.0,
                "initial_eval_loss": initial_eval_loss,
                "resume_eval_loss": resume_eval_loss,
            }
        last_metrics["loss"] = final_loss
        last_metrics["eval_loss"] = final_loss
        prefix_image_tokens = 0
        prefix_total_tokens = 0
        unwrapped_model = _unwrap_model(model)
        if isinstance(unwrapped_model, Pi05FlowMatchingActionPolicy):
            if unwrapped_model.prefix_encoder.vision_encoder_backend == "orbax_paligemma_vision_bridge":
                grid_h, grid_w = int(images.shape[3]) // 14, int(images.shape[4]) // 14
            else:
                grid_h, grid_w = getattr(unwrapped_model.prefix_encoder, "last_image_token_grid", (0, 0))
            if grid_h == 0 or grid_w == 0:
                grid_h, grid_w = unwrapped_model.prefix_encoder.image_token_grid(int(images.shape[3]), int(images.shape[4]))
            prefix_image_tokens = int(images.shape[1]) * grid_h * grid_w
            prefix_total_tokens = 1 + int(prompt_tokens.shape[1]) + prefix_image_tokens
        summary = {
            **last_metrics,
            **pretrained_info,
            "initial_loss": initial_eval_loss,
            "initial_eval_loss": initial_eval_loss,
            "final_loss": final_loss,
            "final_eval_loss": final_loss,
            "loss_delta": initial_eval_loss - final_loss,
            "eval_loss_delta": initial_eval_loss - final_loss,
            "steps_completed": num_steps,
            "start_step": start_step,
            "resumed": resume_path is not None,
            "resume_path": str(resume_path) if resume_path is not None else "",
            "resume_eval_loss": resume_eval_loss,
            "elapsed_seconds": elapsed,
            "steps_per_second": max(num_steps - start_step, 0) / elapsed if elapsed > 0 else 0.0,
            "progress": progress,
            "device": str(self.device),
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_cuda_device_count": torch.cuda.device_count(),
            "selected_device_type": self.device.type,
            "selected_cuda_index": torch.cuda.current_device() if self.device.type == "cuda" else -1,
            "uses_cuda_device": self.device.type == "cuda",
            "data_parallel_enabled": isinstance(model, nn.DataParallel),
            "data_parallel_device_count": len(model.device_ids) if isinstance(model, nn.DataParallel) else 1,
            "data_parallel_device_ids": list(model.device_ids) if isinstance(model, nn.DataParallel) else [],
            "num_training_windows": int(target.shape[0]),
            "input_dim": int(state.shape[1] * state.shape[2] + images.shape[1] * images.shape[2] * images.shape[3] * images.shape[4] * images.shape[5]),
            "state_input_shape_0": int(state.shape[0]),
            "state_input_shape_1": int(state.shape[1]),
            "state_input_shape_2": int(state.shape[2]),
            "image_input_shape_0": int(images.shape[0]),
            "image_input_shape_1": int(images.shape[1]),
            "image_input_shape_2": int(images.shape[2]),
            "image_input_shape_3": int(images.shape[3]),
            "image_input_shape_4": int(images.shape[4]),
            "image_input_shape_5": int(images.shape[5]),
            "prompt_input_shape_0": int(prompt_tokens.shape[0]),
            "prompt_input_shape_1": int(prompt_tokens.shape[1]),
            "prompt_nonpadding_tokens": int(prompt_mask.sum().detach().cpu()),
            "prompt_max_token_id": int(prompt_tokens.max().detach().cpu()) if prompt_tokens.numel() else 0,
            "prompt_vocab_size": int(self.experiment.policy.kwargs.get("prompt_vocab_size", 512)),
            "prompt_restored_vocab_size": int(self.experiment.policy.kwargs.get("prompt_restored_vocab_size", 512)),
            "prompt_fallback_bucket_count": int(
                self.experiment.policy.kwargs.get("prompt_fallback_bucket_count", 8192)
            ),
            "freeze_prompt_embedding": bool(
                self.experiment.policy.kwargs.get("freeze_prompt_embedding", False)
            ),
            "prompt_uses_fallback_embedding": bool(
                int(prompt_tokens.max().detach().cpu()) >= int(self.experiment.policy.kwargs.get("prompt_restored_vocab_size", 512))
            )
            if prompt_tokens.numel()
            else False,
            "prompt_tokenizer_backend": str(
                self.experiment.policy.kwargs.get("prompt_tokenizer_backend", "byte_state_fallback")
            ),
            "prompt_sentencepiece_model_path": str(
                self.experiment.policy.kwargs.get("prompt_sentencepiece_model_path", "")
            ),
            "prefix_camera_count": int(images.shape[1]),
            "prefix_image_tokens": prefix_image_tokens,
            "prefix_prompt_tokens": int(prompt_tokens.shape[1]),
            "prefix_total_tokens": prefix_total_tokens,
            "vision_encoder_backend": str(self.experiment.policy.kwargs.get("vision_encoder_backend", "local_siglip_like")),
            "language_encoder_backend": str(self.experiment.policy.kwargs.get("language_encoder_backend", "local_gemma_like")),
            "uses_local_siglip_like_encoder": str(
                self.experiment.policy.kwargs.get("vision_encoder_backend", "local_siglip_like")
            )
            == "local_siglip_like",
            "uses_orbax_paligemma_vision_bridge": str(
                self.experiment.policy.kwargs.get("vision_encoder_backend", "local_siglip_like")
            )
            == "orbax_paligemma_vision_bridge",
            "uses_local_gemma_like_encoder": str(
                self.experiment.policy.kwargs.get("language_encoder_backend", "local_gemma_like")
            )
            == "local_gemma_like",
            "restore_prefix_llm_parameters": bool(
                self.experiment.policy.kwargs.get("restore_prefix_llm_parameters", False)
            ),
            "has_prefix_llm_parameter_bank": hasattr(getattr(unwrapped_model, "prefix_encoder", None), "prefix_llm")
            and getattr(getattr(unwrapped_model, "prefix_encoder", None), "prefix_llm", None) is not None,
            "execute_prefix_llm_tokens": bool(
                getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_tokens", False)
            ),
            "execute_prefix_llm_context": bool(
                getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_context", False)
            ),
            "cache_prefix_context": cache_prefix_context,
            "cached_prefix_context": cached_prefix_context is not None,
            "cached_prefix_context_shape": list(cached_prefix_context.shape)
            if cached_prefix_context is not None
            else [],
            "cached_prefix_llm_executed": bool(
                cached_prefix_context is not None
                and (
                    getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_tokens", False)
                    or getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_context", False)
                )
            ),
            "prefix_encoder_frozen_for_cache": prefix_encoder_frozen_for_cache,
            "restore_suffix_llm_parameters": bool(
                self.experiment.policy.kwargs.get("restore_suffix_llm_parameters", False)
            ),
            "has_suffix_llm_parameter_bank": hasattr(getattr(unwrapped_model, "action_expert", None), "suffix_llm")
            and getattr(getattr(unwrapped_model, "action_expert", None), "suffix_llm", None) is not None,
            "execute_suffix_llm_parameters": bool(
                getattr(getattr(unwrapped_model, "action_expert", None), "execute_suffix_llm_parameters", False)
            ),
            "target_shape_0": int(target.shape[0]),
            "target_shape_1": int(target.shape[1]),
            "target_shape_2": int(target.shape[2]),
            "experiment_id": self.experiment.experiment_id,
            "algorithm": self.experiment.trainer.algorithm,
            "datasets": self.experiment.dataset_ids,
            "policy_type": self.experiment.policy.policy_type,
            "policy_latent_dim": int(self.experiment.policy.latent_dim),
            "model_hidden_dim": int(getattr(unwrapped_model, "hidden_dim", self.experiment.policy.latent_dim)),
            "model_class": type(unwrapped_model).__name__,
            "wrapped_model_class": type(model).__name__,
            "model_shape_summary": _model_shape_summary(unwrapped_model),
            "flow_matching": isinstance(unwrapped_model, Pi05FlowMatchingActionPolicy),
            "has_prefix_encoder": hasattr(unwrapped_model, "prefix_encoder"),
            "has_action_expert": hasattr(unwrapped_model, "action_expert"),
            "pi05_prefix_suffix_split": hasattr(unwrapped_model, "prefix_encoder") and hasattr(unwrapped_model, "action_expert"),
            "original_state_dim": original_state_dim,
            "original_action_dim": original_action_dim,
            "padded_state_dim": int(state.shape[2]),
            "padded_action_dim": int(target.shape[2]),
            "flow_time_beta_alpha": float(self.experiment.policy.kwargs.get("flow_time_beta_alpha", 1.5)),
            "flow_time_beta_beta": float(self.experiment.policy.kwargs.get("flow_time_beta_beta", 1.0)),
            "uses_prompt_tokens": isinstance(unwrapped_model, Pi05FlowMatchingActionPolicy),
            "discrete_state_input": bool(self.experiment.policy.kwargs.get("discrete_state_input", False)),
        }
        return summary

    def _train_with_lazy_cached_prefix(
        self,
        *,
        num_steps: int,
        log_interval: int,
        learning_rate: float,
        progress_callback: ProgressCallback | None = None,
        checkpoint_callback: CheckpointCallback | None = None,
        save_interval: int | None = None,
        resume_checkpoint: str | Path | None = None,
    ) -> dict[str, Any]:
        _stage_log("[robo-train] train: fitting processors")
        self.processor.fit(self.episodes)
        _stage_log("[robo-train] train: building lazy window index")
        data = self._lazy_window_data()
        original_state_dim = data.state_dim
        original_action_dim = data.action_dim
        sample_state, sample_images, sample_prompt_tokens, sample_prompt_mask = self._lazy_prefix_batch(data, [0])
        sample_target = data.target[:1].to(self.device)
        sample_state, sample_target, _, _ = self._pad_pi05_tensors(sample_state, sample_target)
        data.target = _pad_last_dim(
            data.target,
            int(self.experiment.policy.kwargs.get("max_action_dim", data.target.shape[-1])),
        )
        _stage_log("[robo-train] train: building model")
        model = self._build_model(
            state=sample_state,
            images=sample_images,
            prompt_tokens=sample_prompt_tokens,
            target=sample_target,
        ).to(self.device)
        _stage_log("[robo-train] train: loading pretrained checkpoint")
        resume_path: Path | None = Path(resume_checkpoint) if resume_checkpoint is not None else None
        pretrained_info = (
            self._load_pretrained_checkpoint(model)
            if resume_path is None
            else {
                "pretrained_checkpoint_requested": bool(self.experiment.policy.pretrained_checkpoint),
                "pretrained_checkpoint_status": "skipped_for_resume",
                "pretrained_checkpoint_path": self.experiment.policy.pretrained_checkpoint or "",
                "pretrained_checkpoint_file": "",
                "pretrained_checkpoint_loaded": False,
                "pretrained_loaded_key_count": 0,
                "pretrained_total_key_count": len(model.state_dict()),
                "pretrained_incompatible_key_count": 0,
                "pretrained_unmatched_key_count": 0,
            }
        )
        cache_prefix_context = bool(self.experiment.policy.kwargs.get("cache_prefix_context", False))
        freeze_prefix_encoder = bool(self.experiment.policy.kwargs.get("freeze_prefix_encoder", False))
        prefix_encoder_frozen_for_cache = False
        if cache_prefix_context or freeze_prefix_encoder:
            for parameter in model.prefix_encoder.parameters():
                parameter.requires_grad = False
            prefix_encoder_frozen_for_cache = bool(cache_prefix_context)
        max_cached_prefix_windows = int(self.experiment.policy.kwargs.get("max_cached_prefix_windows", 50_000))
        prefix_cache_sample_count = int(self.experiment.policy.kwargs.get("prefix_cache_sample_count", 0))
        use_cached_prefix_context = cache_prefix_context and data.total_windows <= max_cached_prefix_windows
        cached_window_indices: torch.Tensor | None = None
        cached_prefix_context: torch.Tensor | None = None
        if use_cached_prefix_context:
            _stage_log("[robo-train] train: caching prefix context lazily")
            cached_prefix_context = self._cache_lazy_prefix_context(model, data)
            cached_window_indices = torch.arange(data.total_windows)
        elif cache_prefix_context and prefix_cache_sample_count > 0:
            sample_count = min(prefix_cache_sample_count, data.total_windows)
            sample_generator = torch.Generator()
            sample_generator.manual_seed(self.experiment.seed + 20_000)
            cached_window_indices = torch.randperm(data.total_windows, generator=sample_generator)[:sample_count]
            _stage_log(
                "[robo-train] train: caching sampled prefix context "
                f"sample_count={sample_count} windows={data.total_windows}"
            )
            cached_prefix_context = self._cache_lazy_prefix_context_for_indices(model, data, cached_window_indices)
        else:
            _stage_log(
                "[robo-train] train: using on-demand prefix context "
                f"windows={data.total_windows} threshold={max_cached_prefix_windows}"
            )
        model = self._maybe_wrap_data_parallel(model)
        trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = self._build_optimizer(trainable_parameters, learning_rate)
        start_step = 0
        resume_metrics: dict[str, Any] = {}
        if resume_path is not None:
            start_step, resume_metrics = self._load_checkpoint(resume_path, model=model, optimizer=optimizer)
            if start_step > num_steps:
                raise ValueError(f"resume checkpoint step {start_step} is greater than requested num_steps {num_steps}")

        batch_size = min(int(self.experiment.trainer.batch_size), int(data.total_windows))
        generator = torch.Generator()
        generator.manual_seed(self.experiment.seed)
        eval_generator = torch.Generator()
        eval_generator.manual_seed(self.experiment.seed + 10_000)
        training_window_count = int(cached_prefix_context.shape[0]) if cached_prefix_context is not None else int(data.total_windows)
        eval_window_count = min(
            int(self.experiment.policy.kwargs.get("eval_window_count", 2048)),
            training_window_count,
        )
        eval_indices = torch.randperm(training_window_count, generator=eval_generator)[:eval_window_count]
        eval_source_indices = cached_window_indices[eval_indices] if cached_window_indices is not None else eval_indices
        eval_target = data.target[eval_source_indices]
        eval_noise = torch.randn(eval_target.shape, generator=eval_generator, dtype=eval_target.dtype)
        alpha = float(self.experiment.policy.kwargs.get("flow_time_beta_alpha", 1.5))
        eval_time = torch.rand(eval_window_count, generator=eval_generator, dtype=eval_target.dtype).pow(1.0 / alpha) * 0.999 + 0.001
        initial_eval_loss = float(
            resume_metrics.get(
                "initial_eval_loss",
                self._lazy_eval_loss(model, data, eval_indices, cached_prefix_context, eval_noise, eval_time, source_indices=cached_window_indices),
            )
        )
        resume_eval_loss = self._lazy_eval_loss(model, data, eval_indices, cached_prefix_context, eval_noise, eval_time, source_indices=cached_window_indices)

        started_at = time.perf_counter()
        last_metrics: dict[str, Any] = {}
        progress: list[dict[str, Any]] = []
        for step in range(start_step + 1, num_steps + 1):
            current_lr = self._set_optimizer_learning_rate(optimizer, step, learning_rate)
            indices = torch.randint(0, training_window_count, (batch_size,), generator=generator)
            source_indices = cached_window_indices[indices] if cached_window_indices is not None else indices
            target = data.target[source_indices].to(self.device)
            if cached_prefix_context is not None:
                prefix_context = cached_prefix_context[indices].to(self.device)
                state = images = prompt_tokens = prompt_mask = target
            else:
                state, images, prompt_tokens, prompt_mask = self._lazy_prefix_batch(data, source_indices)
                state = _pad_last_dim(state, int(self.experiment.policy.kwargs.get("max_state_dim", state.shape[-1])))
                prefix_context = None
            noise, time_steps = self._sample_flow_inputs(target, generator=torch.Generator(device=self.device).manual_seed(self.experiment.seed + step))
            optimizer.zero_grad(set_to_none=True)
            action_loss = self._flow_loss(
                model,
                state,
                images,
                prompt_tokens,
                prompt_mask,
                target,
                noise,
                time_steps,
                prefix_context=prefix_context,
            )
            trainable_params = [param for param in model.parameters() if param.requires_grad]
            l2_loss = torch.stack([param.square().mean() for param in trainable_params]).mean()
            loss = action_loss + 1e-6 * l2_loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self._clip_gradient_norm())
            optimizer.step()
            last_metrics = {
                "step": step,
                "episodes": len(data.episodes),
                "batch_size": batch_size,
                "train_batch_loss": float(loss.detach().cpu()),
                "action_loss": float(action_loss.detach().cpu()),
                "regularization_loss": float(l2_loss.detach().cpu()),
                "grad_norm": float(grad_norm.detach().cpu() if isinstance(grad_norm, torch.Tensor) else grad_norm),
                "learning_rate": current_lr,
                "initial_eval_loss": initial_eval_loss,
                "resume_eval_loss": resume_eval_loss,
            }
            if step == 1 or step == num_steps or step % log_interval == 0:
                eval_loss = self._lazy_eval_loss(model, data, eval_indices, cached_prefix_context, eval_noise, eval_time, source_indices=cached_window_indices)
                last_metrics["loss"] = eval_loss
                last_metrics["eval_loss"] = eval_loss
                elapsed = time.perf_counter() - started_at
                event = {
                    **last_metrics,
                    "num_steps": num_steps,
                    "elapsed_seconds": elapsed,
                    "steps_per_second": step / elapsed if elapsed > 0 else 0.0,
                    "loss_delta": initial_eval_loss - eval_loss,
                }
                progress.append(event)
                if progress_callback is not None:
                    progress_callback(event)
            if checkpoint_callback is not None and (
                step == num_steps or (save_interval is not None and step % save_interval == 0)
            ):
                checkpoint_callback(step, {**last_metrics, "num_steps": num_steps}, model, optimizer)

        self.model = model
        elapsed = time.perf_counter() - started_at
        final_loss = self._lazy_eval_loss(model, data, eval_indices, cached_prefix_context, eval_noise, eval_time, source_indices=cached_window_indices)
        last_metrics["loss"] = final_loss
        last_metrics["eval_loss"] = final_loss
        unwrapped_model = _unwrap_model(model)
        grid_h, grid_w = unwrapped_model.prefix_encoder.image_token_grid(data.image_height, data.image_width)
        prefix_image_tokens = int(data.camera_count) * grid_h * grid_w
        prefix_total_tokens = 1 + int(data.prompt_tokens.shape[1]) + prefix_image_tokens
        summary = {
            **last_metrics,
            **pretrained_info,
            "initial_loss": initial_eval_loss,
            "initial_eval_loss": initial_eval_loss,
            "final_loss": final_loss,
            "final_eval_loss": final_loss,
            "loss_delta": initial_eval_loss - final_loss,
            "eval_loss_delta": initial_eval_loss - final_loss,
            "steps_completed": num_steps,
            "start_step": start_step,
            "resumed": resume_path is not None,
            "resume_path": str(resume_path) if resume_path is not None else "",
            "resume_eval_loss": resume_eval_loss,
            "elapsed_seconds": elapsed,
            "steps_per_second": max(num_steps - start_step, 0) / elapsed if elapsed > 0 else 0.0,
            "progress": progress,
            "device": str(self.device),
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_cuda_device_count": torch.cuda.device_count(),
            "selected_device_type": self.device.type,
            "selected_cuda_index": torch.cuda.current_device() if self.device.type == "cuda" else -1,
            "uses_cuda_device": self.device.type == "cuda",
            "data_parallel_enabled": isinstance(model, nn.DataParallel),
            "data_parallel_device_count": len(model.device_ids) if isinstance(model, nn.DataParallel) else 1,
            "data_parallel_device_ids": list(model.device_ids) if isinstance(model, nn.DataParallel) else [],
            "num_training_windows": int(data.total_windows),
            "active_training_windows": int(training_window_count),
            "input_dim": int(data.history_window * data.state_dim + data.camera_count * data.history_window * data.image_height * data.image_width * data.image_channels),
            "state_input_shape_0": int(data.total_windows),
            "state_input_shape_1": int(data.history_window),
            "state_input_shape_2": int(data.state_dim),
            "image_input_shape_0": int(data.total_windows),
            "image_input_shape_1": int(data.camera_count),
            "image_input_shape_2": int(data.history_window),
            "image_input_shape_3": int(data.image_height),
            "image_input_shape_4": int(data.image_width),
            "image_input_shape_5": int(data.image_channels),
            "prompt_input_shape_0": int(data.total_windows),
            "prompt_input_shape_1": int(data.prompt_tokens.shape[1]),
            "prompt_nonpadding_tokens": int(data.prompt_mask.sum()),
            "prompt_max_token_id": int(data.prompt_tokens.max()) if data.prompt_tokens.numel() else 0,
            "prompt_vocab_size": int(self.experiment.policy.kwargs.get("prompt_vocab_size", 512)),
            "prompt_restored_vocab_size": int(self.experiment.policy.kwargs.get("prompt_restored_vocab_size", 512)),
            "prompt_fallback_bucket_count": int(self.experiment.policy.kwargs.get("prompt_fallback_bucket_count", 8192)),
            "freeze_prompt_embedding": bool(self.experiment.policy.kwargs.get("freeze_prompt_embedding", False)),
            "prompt_uses_fallback_embedding": bool(
                int(data.prompt_tokens.max()) >= int(self.experiment.policy.kwargs.get("prompt_restored_vocab_size", 512))
            )
            if data.prompt_tokens.numel()
            else False,
            "prompt_tokenizer_backend": str(self.experiment.policy.kwargs.get("prompt_tokenizer_backend", "byte_state_fallback")),
            "prompt_sentencepiece_model_path": str(self.experiment.policy.kwargs.get("prompt_sentencepiece_model_path", "")),
            "prefix_camera_count": int(data.camera_count),
            "prefix_image_tokens": prefix_image_tokens,
            "prefix_prompt_tokens": int(data.prompt_tokens.shape[1]),
            "prefix_total_tokens": prefix_total_tokens,
            "vision_encoder_backend": str(self.experiment.policy.kwargs.get("vision_encoder_backend", "local_siglip_like")),
            "language_encoder_backend": str(self.experiment.policy.kwargs.get("language_encoder_backend", "local_gemma_like")),
            "uses_local_siglip_like_encoder": False,
            "uses_orbax_paligemma_vision_bridge": str(self.experiment.policy.kwargs.get("vision_encoder_backend", "")) == "orbax_paligemma_vision_bridge",
            "uses_local_gemma_like_encoder": str(self.experiment.policy.kwargs.get("language_encoder_backend", "")) == "local_gemma_like",
            "restore_prefix_llm_parameters": bool(self.experiment.policy.kwargs.get("restore_prefix_llm_parameters", False)),
            "has_prefix_llm_parameter_bank": getattr(getattr(unwrapped_model, "prefix_encoder", None), "prefix_llm", None) is not None,
            "execute_prefix_llm_tokens": bool(getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_tokens", False)),
            "execute_prefix_llm_context": bool(getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_context", False)),
            "cache_prefix_context": cache_prefix_context,
            "cached_prefix_context": cached_prefix_context is not None,
            "cached_prefix_context_shape": list(cached_prefix_context.shape) if cached_prefix_context is not None else [],
            "on_demand_prefix_context": cached_prefix_context is None,
            "sampled_prefix_cache": bool(cached_prefix_context is not None and int(training_window_count) < int(data.total_windows)),
            "prefix_cache_sample_count": int(prefix_cache_sample_count),
            "eval_window_count": int(eval_window_count),
            "cached_prefix_llm_executed": bool(
                getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_tokens", False)
                or getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_context", False)
            ),
            "on_demand_prefix_llm_executed": bool(
                cached_prefix_context is None
                and (
                    getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_tokens", False)
                    or getattr(getattr(unwrapped_model, "prefix_encoder", None), "execute_prefix_llm_context", False)
                )
            ),
            "prefix_encoder_frozen_for_cache": prefix_encoder_frozen_for_cache,
            "restore_suffix_llm_parameters": bool(self.experiment.policy.kwargs.get("restore_suffix_llm_parameters", False)),
            "has_suffix_llm_parameter_bank": getattr(getattr(unwrapped_model, "action_expert", None), "suffix_llm", None) is not None,
            "execute_suffix_llm_parameters": bool(getattr(getattr(unwrapped_model, "action_expert", None), "execute_suffix_llm_parameters", False)),
            "target_shape_0": int(data.total_windows),
            "target_shape_1": int(data.target.shape[1]),
            "target_shape_2": int(data.target.shape[2]),
            "experiment_id": self.experiment.experiment_id,
            "algorithm": self.experiment.trainer.algorithm,
            "datasets": self.experiment.dataset_ids,
            "policy_type": self.experiment.policy.policy_type,
            "policy_latent_dim": int(self.experiment.policy.latent_dim),
            "model_hidden_dim": int(getattr(unwrapped_model, "hidden_dim", self.experiment.policy.latent_dim)),
            "model_class": type(unwrapped_model).__name__,
            "wrapped_model_class": type(model).__name__,
            "model_shape_summary": _model_shape_summary(unwrapped_model),
            "flow_matching": True,
            "has_prefix_encoder": True,
            "has_action_expert": True,
            "pi05_prefix_suffix_split": True,
            "original_state_dim": original_state_dim,
            "original_action_dim": original_action_dim,
            "padded_state_dim": int(sample_state.shape[2]),
            "padded_action_dim": int(data.target.shape[2]),
            "flow_time_beta_alpha": float(self.experiment.policy.kwargs.get("flow_time_beta_alpha", 1.5)),
            "flow_time_beta_beta": float(self.experiment.policy.kwargs.get("flow_time_beta_beta", 1.0)),
            "uses_prompt_tokens": True,
            "discrete_state_input": bool(self.experiment.policy.kwargs.get("discrete_state_input", False)),
            "lazy_window_training": True,
        }
        return summary

    def _maybe_wrap_data_parallel(self, model: nn.Module) -> nn.Module:
        if self.device.type != "cuda" or torch.cuda.device_count() <= 1:
            return model
        if bool(self.experiment.trainer.kwargs.get("disable_data_parallel", False)):
            return model
        return nn.DataParallel(model)

    def _build_optimizer(self, parameters: list[nn.Parameter], learning_rate: float) -> torch.optim.Optimizer:
        kwargs = self.experiment.trainer.kwargs
        return torch.optim.AdamW(
            parameters,
            lr=self._learning_rate_for_step(1, learning_rate),
            betas=(float(kwargs.get("adamw_beta1", 0.9)), float(kwargs.get("adamw_beta2", 0.999))),
            eps=float(kwargs.get("adamw_eps", 1e-8)),
            weight_decay=float(kwargs.get("adamw_weight_decay", 0.01)),
        )

    def _clip_gradient_norm(self) -> float:
        return float(self.experiment.trainer.kwargs.get("clip_gradient_norm", 10.0))

    def _set_optimizer_learning_rate(
        self,
        optimizer: torch.optim.Optimizer,
        step: int,
        peak_learning_rate: float,
    ) -> float:
        learning_rate = self._learning_rate_for_step(step, peak_learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        return learning_rate

    def _learning_rate_for_step(self, step: int, peak_learning_rate: float) -> float:
        schedule = str(self.experiment.trainer.kwargs.get("lr_schedule", "constant")).strip().lower()
        if schedule not in {"warmup_cosine", "cosine_warmup", "kai0_cosine"}:
            return float(peak_learning_rate)
        warmup_steps = int(self.experiment.trainer.kwargs.get("lr_warmup_steps", 1000))
        decay_steps = max(1, int(self.experiment.trainer.kwargs.get("lr_decay_steps", 30000)))
        end_lr = float(self.experiment.trainer.kwargs.get("lr_decay_lr", 2.5e-6))
        peak_lr = float(peak_learning_rate)
        if warmup_steps > 0 and step <= warmup_steps:
            init_lr = peak_lr / float(warmup_steps + 1)
            progress = step / float(warmup_steps)
            return init_lr + (peak_lr - init_lr) * progress
        cosine_step = min(max(step - warmup_steps, 0), decay_steps)
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * cosine_step / float(decay_steps)))
        return end_lr + (peak_lr - end_lr) * cosine_decay

    def _load_pretrained_checkpoint(self, model: nn.Module) -> dict[str, Any]:
        requested_path = self.experiment.policy.pretrained_checkpoint or ""
        total_keys = len(model.state_dict())
        info: dict[str, Any] = {
            "pretrained_checkpoint_requested": bool(requested_path),
            "pretrained_checkpoint_status": "not_configured",
            "pretrained_checkpoint_path": requested_path,
            "pretrained_checkpoint_file": "",
            "pretrained_checkpoint_loaded": False,
            "pretrained_loaded_key_count": 0,
            "pretrained_total_key_count": total_keys,
            "pretrained_incompatible_key_count": 0,
            "pretrained_unmatched_key_count": 0,
        }
        if not requested_path:
            return info
        path = Path(requested_path)
        if self._is_orbax_checkpoint_path(path):
            return self._load_orbax_projection_checkpoint(path, model=model, info=info)
        checkpoint_file = self._resolve_pretrained_checkpoint_file(path)
        if checkpoint_file is None:
            info["pretrained_checkpoint_status"] = "missing"
            return info
        info["pretrained_checkpoint_file"] = str(checkpoint_file)
        try:
            checkpoint = torch.load(checkpoint_file, map_location=self.device)
        except (OSError, RuntimeError, ValueError) as exc:
            info["pretrained_checkpoint_status"] = f"unreadable:{type(exc).__name__}"
            return info
        state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state_dict, Mapping):
            info["pretrained_checkpoint_status"] = "unsupported_format"
            return info
        current_state = model.state_dict()
        compatible_state: dict[str, torch.Tensor] = {}
        incompatible_count = 0
        for key, value in state_dict.items():
            if not isinstance(key, str) or key not in current_state or not isinstance(value, torch.Tensor):
                continue
            if current_state[key].shape == value.shape:
                compatible_state[key] = value.to(device=current_state[key].device, dtype=current_state[key].dtype)
            else:
                incompatible_count += 1
        if not compatible_state:
            info["pretrained_checkpoint_status"] = "no_matching_keys"
            info["pretrained_incompatible_key_count"] = incompatible_count
            info["pretrained_unmatched_key_count"] = total_keys
            return info
        current_state.update(compatible_state)
        model.load_state_dict(current_state)
        info["pretrained_checkpoint_status"] = "loaded"
        info["pretrained_checkpoint_loaded"] = True
        info["pretrained_loaded_key_count"] = len(compatible_state)
        info["pretrained_incompatible_key_count"] = incompatible_count
        info["pretrained_unmatched_key_count"] = total_keys - len(compatible_state)
        return info

    def _load_orbax_projection_checkpoint(
        self,
        path: Path,
        *,
        model: nn.Module,
        info: dict[str, Any],
    ) -> dict[str, Any]:
        info["pretrained_checkpoint_file"] = str(path)
        current_state = model.state_dict()
        prompt_vocab_size = int(
            current_state.get(
                "prefix_encoder.prompt_encoder.token_embedding.weight",
                torch.empty((0, 0)),
            ).shape[0]
        )
        try:
            restored = self._restore_orbax_checkpoint(
                path,
                prompt_vocab_size=prompt_vocab_size,
                restore_prefix_llm=any(key.startswith("prefix_encoder.prefix_llm.") for key in current_state),
                restore_suffix_llm=any(key.startswith("action_expert.suffix_llm.") for key in current_state),
            )
        except ModuleNotFoundError as exc:
            info["pretrained_checkpoint_status"] = "missing_orbax_dependency"
            info["pretrained_checkpoint_error"] = exc.name or type(exc).__name__
            return info
        except Exception as exc:
            info["pretrained_checkpoint_status"] = f"unreadable_orbax:{type(exc).__name__}"
            info["pretrained_checkpoint_error"] = str(exc)[:500]
            return info

        orbax_state = {
            **self._orbax_projection_state_dict(restored),
            **self._orbax_paligemma_vision_state_dict(restored),
            **self._orbax_paligemma_prompt_state_dict(restored),
            **self._orbax_prefix_llm_parameter_bank_state_dict(restored),
            **self._orbax_suffix_llm_parameter_bank_state_dict(restored),
        }
        if not orbax_state:
            info["pretrained_checkpoint_status"] = "orbax_no_projection_keys"
            return info

        compatible_state: dict[str, torch.Tensor] = {}
        incompatible_count = 0
        for key, value in orbax_state.items():
            if key not in current_state:
                continue
            tensor = torch.as_tensor(value, device=current_state[key].device, dtype=current_state[key].dtype)
            if current_state[key].shape == tensor.shape:
                compatible_state[key] = tensor
            else:
                incompatible_count += 1

        if not compatible_state:
            info["pretrained_checkpoint_status"] = "orbax_no_matching_projection_shapes"
            info["pretrained_incompatible_key_count"] = incompatible_count
            info["pretrained_unmatched_key_count"] = len(current_state)
            return info

        current_state.update(compatible_state)
        model.load_state_dict(current_state)
        vision_loaded = any(key.startswith("prefix_encoder.image_encoder.") for key in compatible_state)
        prompt_loaded = any(key.startswith("prefix_encoder.prompt_encoder.") for key in compatible_state)
        if vision_loaded and prompt_loaded:
            checkpoint_status = "loaded_orbax_projection_vision_and_prompt"
        elif vision_loaded:
            checkpoint_status = "loaded_orbax_projection_and_vision"
        elif prompt_loaded:
            checkpoint_status = "loaded_orbax_projection_and_prompt"
        else:
            checkpoint_status = "loaded_orbax_projection"
        info["pretrained_checkpoint_status"] = checkpoint_status
        info["pretrained_checkpoint_loaded"] = True
        info["pretrained_loaded_key_count"] = len(compatible_state)
        info["pretrained_loaded_vision_key_count"] = sum(
            1 for key in compatible_state if key.startswith("prefix_encoder.image_encoder.")
        )
        info["pretrained_loaded_prompt_key_count"] = sum(
            1 for key in compatible_state if key.startswith("prefix_encoder.prompt_encoder.")
        )
        info["pretrained_loaded_prefix_llm_key_count"] = sum(
            1 for key in compatible_state if key.startswith("prefix_encoder.prefix_llm.")
        )
        info["pretrained_loaded_suffix_llm_key_count"] = sum(
            1 for key in compatible_state if key.startswith("action_expert.suffix_llm.")
        )
        info["pretrained_loaded_key_summaries"] = _loaded_tensor_summaries(compatible_state)
        info["pretrained_loaded_projection_key_count"] = (
            len(compatible_state)
            - int(info["pretrained_loaded_vision_key_count"])
            - int(info["pretrained_loaded_prompt_key_count"])
            - int(info["pretrained_loaded_prefix_llm_key_count"])
            - int(info["pretrained_loaded_suffix_llm_key_count"])
        )
        info["pretrained_incompatible_key_count"] = incompatible_count
        info["pretrained_unmatched_key_count"] = len(current_state) - len(compatible_state)
        return info

    @staticmethod
    def _restore_orbax_checkpoint(
        path: Path,
        *,
        prompt_vocab_size: int = 0,
        restore_prefix_llm: bool = False,
        restore_suffix_llm: bool = False,
    ) -> Any:
        restore_path = path / "params" if (path / "params").is_dir() else path
        from orbax.checkpoint import serialization
        import tensorstore as ts

        modules = ("action_in_proj", "time_mlp_in", "time_mlp_out", "action_out_proj")
        restored = {"params": {}}
        for module_name in modules:
            restored["params"][module_name] = {}
            for leaf_name in ("kernel", "bias"):
                restored["params"][module_name][leaf_name] = TorchBehaviorCloningTrainer._read_orbax_tensor(
                    restore_path=restore_path,
                    array_names=[
                        f"params.{module_name}.{leaf_name}",
                        f"params.{module_name}.{leaf_name}.value",
                    ],
                    serialization=serialization,
                    tensorstore=ts,
                )
        restored["params"]["PaliGemma"] = {"img": {"embedding": {}}}
        for leaf_name in ("kernel", "bias"):
            restored["params"]["PaliGemma"]["img"]["embedding"][leaf_name] = (
                TorchBehaviorCloningTrainer._read_orbax_tensor(
                    restore_path=restore_path,
                    array_names=[
                        f"params.PaliGemma.img.embedding.{leaf_name}",
                        f"params.PaliGemma.img.embedding.{leaf_name}.value",
                    ],
                    serialization=serialization,
                    tensorstore=ts,
                )
            )
        restored["params"]["PaliGemma"]["img"]["head"] = {}
        for leaf_name in ("kernel", "bias"):
            value = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
                restore_path=restore_path,
                array_names=[
                    f"params.PaliGemma.img.head.{leaf_name}",
                    f"params.PaliGemma.img.head.{leaf_name}.value",
                ],
                serialization=serialization,
                tensorstore=ts,
            )
            if value is not None:
                restored["params"]["PaliGemma"]["img"]["head"][leaf_name] = value
        restored["params"]["PaliGemma"]["img"]["Transformer"] = {"encoder_norm": {}}
        encoder_norm_scale = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
            restore_path=restore_path,
            array_names=[
                "params.PaliGemma.img.Transformer.encoder_norm.scale",
                "params.PaliGemma.img.Transformer.encoder_norm.scale.value",
            ],
            serialization=serialization,
            tensorstore=ts,
        )
        if encoder_norm_scale is not None:
            restored["params"]["PaliGemma"]["img"]["Transformer"]["encoder_norm"]["scale"] = encoder_norm_scale
        encoder_norm_bias = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
            restore_path=restore_path,
            array_names=[
                "params.PaliGemma.img.Transformer.encoder_norm.bias",
                "params.PaliGemma.img.Transformer.encoder_norm.bias.value",
            ],
            serialization=serialization,
            tensorstore=ts,
        )
        if encoder_norm_bias is not None:
            restored["params"]["PaliGemma"]["img"]["Transformer"]["encoder_norm"]["bias"] = encoder_norm_bias
        restored["params"]["PaliGemma"]["img"]["Transformer"]["encoderblock"] = (
            TorchBehaviorCloningTrainer._restore_orbax_paligemma_image_transformer_blocks(
                restore_path=restore_path,
                serialization=serialization,
                tensorstore=ts,
            )
        )
        pos_embedding = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
            restore_path=restore_path,
            array_names=[
                "params.PaliGemma.img.pos_embedding",
                "params.PaliGemma.img.pos_embedding.value",
            ],
            serialization=serialization,
            tensorstore=ts,
        )
        if pos_embedding is not None:
            restored["params"]["PaliGemma"]["img"]["pos_embedding"] = pos_embedding
        if prompt_vocab_size > 0:
            restored["params"]["PaliGemma"]["llm"] = {"embedder": {}, "final_norm": {}}
            restored["params"]["PaliGemma"]["llm"]["embedder"]["input_embedding"] = (
                TorchBehaviorCloningTrainer._read_orbax_tensor(
                    restore_path=restore_path,
                    array_names=[
                        "params.PaliGemma.llm.embedder.input_embedding",
                        "params.PaliGemma.llm.embedder.input_embedding.value",
                    ],
                    serialization=serialization,
                    tensorstore=ts,
                    selection=(slice(0, prompt_vocab_size), slice(None)),
                )
            )
            llm_final_norm_scale = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
                restore_path=restore_path,
                array_names=[
                    "params.PaliGemma.llm.final_norm.scale",
                    "params.PaliGemma.llm.final_norm.scale.value",
                ],
                serialization=serialization,
                tensorstore=ts,
            )
            if llm_final_norm_scale is not None:
                restored["params"]["PaliGemma"]["llm"]["final_norm"]["scale"] = llm_final_norm_scale
            if restore_prefix_llm:
                _deep_update_mapping(
                    restored["params"]["PaliGemma"]["llm"],
                    TorchBehaviorCloningTrainer._restore_orbax_prefix_llm_parameter_bank(
                        restore_path=restore_path,
                        serialization=serialization,
                        tensorstore=ts,
                    ),
                )
            if restore_suffix_llm:
                _deep_update_mapping(
                    restored["params"]["PaliGemma"]["llm"],
                    TorchBehaviorCloningTrainer._restore_orbax_suffix_llm_parameter_bank(
                        restore_path=restore_path,
                        serialization=serialization,
                        tensorstore=ts,
                    ),
                )
        return restored

    @staticmethod
    def _restore_orbax_prefix_llm_parameter_bank(
        *,
        restore_path: Path,
        serialization: Any,
        tensorstore: Any,
    ) -> dict[str, Any]:
        array_map = {
            ("layers", "attn", "attn_vec_einsum", "w"): "params.PaliGemma.llm.layers.attn.attn_vec_einsum.w",
            ("layers", "attn", "kv_einsum", "w"): "params.PaliGemma.llm.layers.attn.kv_einsum.w",
            ("layers", "attn", "q_einsum", "w"): "params.PaliGemma.llm.layers.attn.q_einsum.w",
            ("layers", "mlp", "gating_einsum"): "params.PaliGemma.llm.layers.mlp.gating_einsum",
            ("layers", "mlp", "linear"): "params.PaliGemma.llm.layers.mlp.linear",
            ("layers", "pre_attention_norm", "scale"): "params.PaliGemma.llm.layers.pre_attention_norm.scale",
            ("layers", "pre_ffw_norm", "scale"): "params.PaliGemma.llm.layers.pre_ffw_norm.scale",
        }
        restored: dict[str, Any] = {}
        for path_parts, array_name in array_map.items():
            value = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
                restore_path=restore_path,
                array_names=[array_name, f"{array_name}.value"],
                serialization=serialization,
                tensorstore=tensorstore,
            )
            if value is None:
                continue
            cursor = restored
            for part in path_parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[path_parts[-1]] = value
        return restored

    @staticmethod
    def _restore_orbax_suffix_llm_parameter_bank(
        *,
        restore_path: Path,
        serialization: Any,
        tensorstore: Any,
    ) -> dict[str, Any]:
        array_map = {
            ("final_norm_1", "Dense_0", "bias"): "params.PaliGemma.llm.final_norm_1.Dense_0.bias",
            ("final_norm_1", "Dense_0", "kernel"): "params.PaliGemma.llm.final_norm_1.Dense_0.kernel",
            ("layers", "attn", "attn_vec_einsum_1", "w"): "params.PaliGemma.llm.layers.attn.attn_vec_einsum_1.w",
            ("layers", "attn", "kv_einsum_1", "w"): "params.PaliGemma.llm.layers.attn.kv_einsum_1.w",
            ("layers", "attn", "q_einsum_1", "w"): "params.PaliGemma.llm.layers.attn.q_einsum_1.w",
            ("layers", "mlp_1", "gating_einsum"): "params.PaliGemma.llm.layers.mlp_1.gating_einsum",
            ("layers", "mlp_1", "linear"): "params.PaliGemma.llm.layers.mlp_1.linear",
            ("layers", "pre_attention_norm_1", "Dense_0", "bias"): "params.PaliGemma.llm.layers.pre_attention_norm_1.Dense_0.bias",
            ("layers", "pre_attention_norm_1", "Dense_0", "kernel"): "params.PaliGemma.llm.layers.pre_attention_norm_1.Dense_0.kernel",
            ("layers", "pre_ffw_norm_1", "Dense_0", "bias"): "params.PaliGemma.llm.layers.pre_ffw_norm_1.Dense_0.bias",
            ("layers", "pre_ffw_norm_1", "Dense_0", "kernel"): "params.PaliGemma.llm.layers.pre_ffw_norm_1.Dense_0.kernel",
        }
        restored: dict[str, Any] = {}
        for path_parts, array_name in array_map.items():
            value = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
                restore_path=restore_path,
                array_names=[array_name, f"{array_name}.value"],
                serialization=serialization,
                tensorstore=tensorstore,
            )
            if value is None:
                continue
            cursor = restored
            for part in path_parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[path_parts[-1]] = value
        return restored

    @staticmethod
    def _restore_orbax_paligemma_image_transformer_blocks(
        *,
        restore_path: Path,
        serialization: Any,
        tensorstore: Any,
    ) -> dict[str, Any]:
        array_map = {
            ("LayerNorm_0", "bias"): "params.PaliGemma.img.Transformer.encoderblock.LayerNorm_0.bias",
            ("LayerNorm_0", "scale"): "params.PaliGemma.img.Transformer.encoderblock.LayerNorm_0.scale",
            ("LayerNorm_1", "bias"): "params.PaliGemma.img.Transformer.encoderblock.LayerNorm_1.bias",
            ("LayerNorm_1", "scale"): "params.PaliGemma.img.Transformer.encoderblock.LayerNorm_1.scale",
            ("MlpBlock_0", "Dense_0", "bias"): "params.PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_0.bias",
            ("MlpBlock_0", "Dense_0", "kernel"): "params.PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_0.kernel",
            ("MlpBlock_0", "Dense_1", "bias"): "params.PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_1.bias",
            ("MlpBlock_0", "Dense_1", "kernel"): "params.PaliGemma.img.Transformer.encoderblock.MlpBlock_0.Dense_1.kernel",
            ("MultiHeadDotProductAttention_0", "key", "bias"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.key.bias",
            ("MultiHeadDotProductAttention_0", "key", "kernel"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.key.kernel",
            ("MultiHeadDotProductAttention_0", "out", "bias"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.out.bias",
            ("MultiHeadDotProductAttention_0", "out", "kernel"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.out.kernel",
            ("MultiHeadDotProductAttention_0", "query", "bias"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.query.bias",
            ("MultiHeadDotProductAttention_0", "query", "kernel"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.query.kernel",
            ("MultiHeadDotProductAttention_0", "value", "bias"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.value.bias",
            ("MultiHeadDotProductAttention_0", "value", "kernel"): "params.PaliGemma.img.Transformer.encoderblock.MultiHeadDotProductAttention_0.value.kernel",
        }
        restored: dict[str, Any] = {}
        for path_parts, array_name in array_map.items():
            value = TorchBehaviorCloningTrainer._read_optional_orbax_tensor(
                restore_path=restore_path,
                array_names=[array_name, f"{array_name}.value"],
                serialization=serialization,
                tensorstore=tensorstore,
            )
            if value is None:
                continue
            cursor = restored
            for part in path_parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[path_parts[-1]] = value
        return restored

    @staticmethod
    def _read_orbax_tensor(
        *,
        restore_path: Path,
        array_names: list[str],
        serialization: Any,
        tensorstore: Any,
        selection: tuple[slice, ...] | None = None,
    ) -> np.ndarray:
        last_error: Exception | None = None
        for array_name in array_names:
            tensor_path = restore_path.resolve() / array_name
            spec = serialization.get_tensorstore_spec(str(tensor_path), ocdbt=True)
            try:
                store = tensorstore.open(spec, open=True).result()
                if selection is not None:
                    store = store[selection]
                return np.asarray(store.read().result())
            except (ValueError, RuntimeError) as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise ValueError(f"no orbax array names provided for {restore_path}")

    @staticmethod
    def _read_optional_orbax_tensor(
        *,
        restore_path: Path,
        array_names: list[str],
        serialization: Any,
        tensorstore: Any,
        selection: tuple[slice, ...] | None = None,
    ) -> np.ndarray | None:
        try:
            return TorchBehaviorCloningTrainer._read_orbax_tensor(
                restore_path=restore_path,
                array_names=array_names,
                serialization=serialization,
                tensorstore=tensorstore,
                selection=selection,
            )
        except (ValueError, RuntimeError):
            return None

    @classmethod
    def _orbax_projection_state_dict(cls, restored: Any) -> dict[str, np.ndarray]:
        flat = cls._flatten_mapping(restored)
        module_map = {
            "action_in_proj": "action_expert.action_in_proj",
            "time_mlp_in": "action_expert.time_mlp_in",
            "time_mlp_out": "action_expert.time_mlp_out",
            "action_out_proj": "action_expert.action_out_proj",
        }
        state: dict[str, np.ndarray] = {}
        for orbax_module, torch_prefix in module_map.items():
            kernel = cls._lookup_flat_value(flat, "params", orbax_module, "kernel")
            bias = cls._lookup_flat_value(flat, "params", orbax_module, "bias")
            if kernel is not None:
                state[f"{torch_prefix}.weight"] = np.asarray(kernel).T
            if bias is not None:
                state[f"{torch_prefix}.bias"] = np.asarray(bias)
        return state

    @classmethod
    def _orbax_paligemma_vision_state_dict(cls, restored: Any) -> dict[str, np.ndarray]:
        flat = cls._flatten_mapping(restored)
        state: dict[str, np.ndarray] = {}
        kernel = cls._lookup_flat_value(flat, "params", "PaliGemma", "img", "embedding", "kernel")
        bias = cls._lookup_flat_value(flat, "params", "PaliGemma", "img", "embedding", "bias")
        head_kernel = cls._lookup_flat_value(flat, "params", "PaliGemma", "img", "head", "kernel")
        head_bias = cls._lookup_flat_value(flat, "params", "PaliGemma", "img", "head", "bias")
        encoder_norm_scale = cls._lookup_flat_value(
            flat, "params", "PaliGemma", "img", "Transformer", "encoder_norm", "scale"
        )
        encoder_norm_bias = cls._lookup_flat_value(
            flat, "params", "PaliGemma", "img", "Transformer", "encoder_norm", "bias"
        )
        pos_embedding = cls._lookup_flat_value(flat, "params", "PaliGemma", "img", "pos_embedding")
        if kernel is not None:
            state["prefix_encoder.image_encoder.patch_embedding.weight"] = np.asarray(kernel).transpose(3, 2, 0, 1)
        if bias is not None:
            state["prefix_encoder.image_encoder.patch_embedding.bias"] = np.asarray(bias)
        if head_kernel is not None:
            state["prefix_encoder.image_encoder.prefix_projection.1.weight"] = np.asarray(head_kernel).T
        if head_bias is not None:
            state["prefix_encoder.image_encoder.prefix_projection.1.bias"] = np.asarray(head_bias)
        if encoder_norm_scale is not None:
            state["prefix_encoder.image_encoder.prefix_projection.0.weight"] = np.asarray(encoder_norm_scale)
        if encoder_norm_bias is not None:
            state["prefix_encoder.image_encoder.prefix_projection.0.bias"] = np.asarray(encoder_norm_bias)
        if pos_embedding is not None:
            state["prefix_encoder.image_encoder.pos_embedding"] = np.asarray(pos_embedding)
        state.update(cls._orbax_paligemma_image_transformer_state_dict(flat))
        return state

    @classmethod
    def _orbax_paligemma_image_transformer_state_dict(
        cls,
        flat: Mapping[tuple[str, ...], Any],
    ) -> dict[str, np.ndarray]:
        key_map = {
            ("LayerNorm_0", "bias"): "layernorm_0_bias",
            ("LayerNorm_0", "scale"): "layernorm_0_scale",
            ("LayerNorm_1", "bias"): "layernorm_1_bias",
            ("LayerNorm_1", "scale"): "layernorm_1_scale",
            ("MlpBlock_0", "Dense_0", "bias"): "mlp_dense_0_bias",
            ("MlpBlock_0", "Dense_0", "kernel"): "mlp_dense_0_kernel",
            ("MlpBlock_0", "Dense_1", "bias"): "mlp_dense_1_bias",
            ("MlpBlock_0", "Dense_1", "kernel"): "mlp_dense_1_kernel",
            ("MultiHeadDotProductAttention_0", "key", "bias"): "attn_key_bias",
            ("MultiHeadDotProductAttention_0", "key", "kernel"): "attn_key_kernel",
            ("MultiHeadDotProductAttention_0", "out", "bias"): "attn_out_bias",
            ("MultiHeadDotProductAttention_0", "out", "kernel"): "attn_out_kernel",
            ("MultiHeadDotProductAttention_0", "query", "bias"): "attn_query_bias",
            ("MultiHeadDotProductAttention_0", "query", "kernel"): "attn_query_kernel",
            ("MultiHeadDotProductAttention_0", "value", "bias"): "attn_value_bias",
            ("MultiHeadDotProductAttention_0", "value", "kernel"): "attn_value_kernel",
        }
        state: dict[str, np.ndarray] = {}
        for suffix, local_name in key_map.items():
            value = cls._lookup_flat_value(
                flat,
                "params",
                "PaliGemma",
                "img",
                "Transformer",
                "encoderblock",
                *suffix,
            )
            if value is not None:
                state[f"prefix_encoder.image_encoder.transformer.{local_name}"] = np.asarray(value)
        return state

    @classmethod
    def _orbax_paligemma_prompt_state_dict(cls, restored: Any) -> dict[str, np.ndarray]:
        flat = cls._flatten_mapping(restored)
        embedding = cls._lookup_flat_value(
            flat,
            "params",
            "PaliGemma",
            "llm",
            "embedder",
            "input_embedding",
        )
        final_norm_scale = cls._lookup_flat_value(flat, "params", "PaliGemma", "llm", "final_norm", "scale")
        state: dict[str, np.ndarray] = {}
        if embedding is None:
            pass
        else:
            state["prefix_encoder.prompt_encoder.token_embedding.weight"] = np.asarray(embedding)
        if final_norm_scale is not None:
            state["prefix_encoder.prompt_encoder.final_norm.weight"] = np.asarray(final_norm_scale)
        return state

    @classmethod
    def _orbax_prefix_llm_parameter_bank_state_dict(cls, restored: Any) -> dict[str, np.ndarray]:
        flat = cls._flatten_mapping(restored)
        key_map = {
            ("layers", "attn", "attn_vec_einsum", "w"): "attn_out_kernel",
            ("layers", "attn", "kv_einsum", "w"): "attn_kv_kernel",
            ("layers", "attn", "q_einsum", "w"): "attn_q_kernel",
            ("layers", "mlp", "gating_einsum"): "mlp_gating_kernel",
            ("layers", "mlp", "linear"): "mlp_linear_kernel",
            ("layers", "pre_attention_norm", "scale"): "pre_attention_norm_scale",
            ("layers", "pre_ffw_norm", "scale"): "pre_ffw_norm_scale",
        }
        state: dict[str, np.ndarray] = {}
        for suffix, local_name in key_map.items():
            value = cls._lookup_flat_value(flat, "params", "PaliGemma", "llm", *suffix)
            if value is not None:
                state[f"prefix_encoder.prefix_llm.{local_name}"] = np.asarray(value)
        return state

    @classmethod
    def _orbax_suffix_llm_parameter_bank_state_dict(cls, restored: Any) -> dict[str, np.ndarray]:
        flat = cls._flatten_mapping(restored)
        key_map = {
            ("final_norm_1", "Dense_0", "bias"): "final_norm_dense_bias",
            ("final_norm_1", "Dense_0", "kernel"): "final_norm_dense_kernel",
            ("layers", "attn", "attn_vec_einsum_1", "w"): "attn_out_kernel",
            ("layers", "attn", "kv_einsum_1", "w"): "attn_kv_kernel",
            ("layers", "attn", "q_einsum_1", "w"): "attn_q_kernel",
            ("layers", "mlp_1", "gating_einsum"): "mlp_gating_kernel",
            ("layers", "mlp_1", "linear"): "mlp_linear_kernel",
            ("layers", "pre_attention_norm_1", "Dense_0", "bias"): "pre_attention_norm_dense_bias",
            ("layers", "pre_attention_norm_1", "Dense_0", "kernel"): "pre_attention_norm_dense_kernel",
            ("layers", "pre_ffw_norm_1", "Dense_0", "bias"): "pre_ffw_norm_dense_bias",
            ("layers", "pre_ffw_norm_1", "Dense_0", "kernel"): "pre_ffw_norm_dense_kernel",
        }
        state: dict[str, np.ndarray] = {}
        for suffix, local_name in key_map.items():
            value = cls._lookup_flat_value(flat, "params", "PaliGemma", "llm", *suffix)
            if value is not None:
                state[f"action_expert.suffix_llm.{local_name}"] = np.asarray(value)
        return state

    @classmethod
    def _flatten_mapping(cls, value: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
        if isinstance(value, Mapping):
            flattened: dict[tuple[str, ...], Any] = {}
            for key, child in value.items():
                flattened.update(cls._flatten_mapping(child, (*prefix, str(key))))
            return flattened
        return {prefix: value}

    @staticmethod
    def _lookup_flat_value(flat: Mapping[tuple[str, ...], Any], *suffix: str) -> Any:
        target = tuple(suffix)
        for key, value in flat.items():
            if key[-len(target) :] == target or key[-len(target) - 1 :] == (*target, "value"):
                return value
        return None

    @staticmethod
    def _is_orbax_checkpoint_path(path: Path) -> bool:
        if not path.exists():
            return False
        candidates = [path]
        if (path / "params").is_dir():
            candidates.append(path / "params")
        if (path / "train_state").is_dir():
            candidates.append(path / "train_state")
        return any(
            (candidate / "_METADATA").is_file()
            or (candidate / "manifest.ocdbt").is_file()
            or (candidate / "ocdbt.process_0").exists()
            for candidate in candidates
        )

    @staticmethod
    def _resolve_pretrained_checkpoint_file(path: Path) -> Path | None:
        if path.is_file():
            return path
        if not path.is_dir():
            return None
        candidates = [
            path / "model.pt",
            path / "params" / "model.pt",
            path / "train_state" / "train_state.pt",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        numeric_steps = [child for child in path.iterdir() if child.is_dir() and child.name.isdigit()]
        for step_dir in sorted(numeric_steps, key=lambda child: int(child.name), reverse=True):
            candidate = step_dir / "model.pt"
            if candidate.is_file():
                return candidate
            candidate = step_dir / "params" / "model.pt"
            if candidate.is_file():
                return candidate
        return None

    def _build_model(
        self,
        *,
        state: torch.Tensor,
        images: torch.Tensor,
        prompt_tokens: torch.Tensor,
        target: torch.Tensor,
    ) -> nn.Module:
        model_kwargs = {
            "state_dim": state.shape[1] * state.shape[2],
            "camera_count": images.shape[1],
            "hidden_dim": int(self.experiment.policy.kwargs.get("prefix_hidden_dim", self.experiment.policy.latent_dim)),
            "action_horizon": target.shape[1],
            "action_dim": target.shape[2],
        }
        if self.experiment.policy.policy_type == "torch_pi05_flow":
            return Pi05FlowMatchingActionPolicy(
                **model_kwargs,
                max_token_len=prompt_tokens.shape[1],
                vocab_size=int(self.experiment.policy.kwargs.get("prompt_vocab_size", 512)),
                restored_vocab_size=int(self.experiment.policy.kwargs.get("prompt_restored_vocab_size", 512)),
                fallback_bucket_count=int(self.experiment.policy.kwargs.get("prompt_fallback_bucket_count", 8192)),
                freeze_prompt_embedding=bool(self.experiment.policy.kwargs.get("freeze_prompt_embedding", False)),
                action_expert_hidden_dim=int(self.experiment.policy.kwargs.get("action_expert_hidden_dim", 1024)),
                time_embedding_dim=int(self.experiment.policy.kwargs.get("time_embedding_dim", 1024)),
                restore_prefix_llm_parameters=bool(
                    self.experiment.policy.kwargs.get("restore_prefix_llm_parameters", False)
                ),
                execute_prefix_llm_tokens=bool(
                    self.experiment.policy.kwargs.get("execute_prefix_llm_tokens", False)
                ),
                execute_prefix_llm_context=bool(
                    self.experiment.policy.kwargs.get("execute_prefix_llm_context", False)
                ),
                restore_suffix_llm_parameters=bool(
                    self.experiment.policy.kwargs.get("restore_suffix_llm_parameters", False)
                ),
                execute_suffix_llm_parameters=bool(
                    self.experiment.policy.kwargs.get("execute_suffix_llm_parameters", False)
                ),
                vision_encoder_backend=str(self.experiment.policy.kwargs.get("vision_encoder_backend", "local_siglip_like")),
                language_encoder_backend=str(
                    self.experiment.policy.kwargs.get("language_encoder_backend", "local_gemma_like")
                ),
            )
        return VisionStateActionPolicy(**model_kwargs)

    def _pad_pi05_tensors(
        self,
        state: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        original_state_dim = int(state.shape[2])
        original_action_dim = int(target.shape[2])
        if self.experiment.policy.policy_type != "torch_pi05_flow":
            return state, target, original_state_dim, original_action_dim
        max_state_dim = int(self.experiment.policy.kwargs.get("max_state_dim", state.shape[2]))
        max_action_dim = int(self.experiment.policy.kwargs.get("max_action_dim", target.shape[2]))
        if state.shape[2] > max_state_dim:
            raise ValueError(f"state dim {state.shape[2]} exceeds configured max_state_dim {max_state_dim}")
        if target.shape[2] > max_action_dim:
            raise ValueError(f"action dim {target.shape[2]} exceeds configured max_action_dim {max_action_dim}")
        state = _pad_last_dim(state, max_state_dim)
        target = _pad_last_dim(target, max_action_dim)
        return state, target, original_state_dim, original_action_dim

    def _load_checkpoint(
        self,
        path: Path,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> tuple[int, dict[str, Any]]:
        checkpoint = torch.load(path, map_location=self.device)
        _unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        return int(checkpoint.get("step", 0)), dict(checkpoint.get("metrics", {}))

    def _cache_prefix_context(
        self,
        model: Pi05FlowMatchingActionPolicy,
        *,
        state: torch.Tensor,
        images: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        for parameter in model.prefix_encoder.parameters():
            parameter.requires_grad = False
        model.eval()
        contexts: list[torch.Tensor] = []
        batch_size = max(1, min(int(self.experiment.trainer.batch_size), int(state.shape[0])))
        with torch.no_grad():
            for start in range(0, int(state.shape[0]), batch_size):
                stop = min(start + batch_size, int(state.shape[0]))
                contexts.append(
                    model.prefix_encoder(
                        state[start:stop],
                        images[start:stop],
                        prompt_tokens[start:stop],
                        prompt_mask[start:stop],
                    ).detach()
                )
        model.train()
        return torch.cat(contexts, dim=0)

    def _cache_lazy_prefix_context(
        self,
        model: Pi05FlowMatchingActionPolicy,
        data: _LazyWindowData,
    ) -> torch.Tensor:
        model.eval()
        contexts: list[torch.Tensor] = []
        batch_size = max(1, min(int(self.experiment.trainer.batch_size), int(data.total_windows)))
        with torch.no_grad():
            for episode_idx, episode in enumerate(data.episodes):
                if episode_idx == 0 or (episode_idx + 1) % 25 == 0 or episode_idx + 1 == len(data.episodes):
                    _stage_log(
                        "[robo-train] train: prefix cache "
                        f"episode={episode_idx + 1}/{len(data.episodes)} "
                        f"windows={int(data.offsets[episode_idx])}/{data.total_windows}"
                    )
                offset = int(data.offsets[episode_idx])
                episode_images: list[np.ndarray] = []
                for image_source in episode.images:
                    if isinstance(image_source, StreamData):
                        episode_images.append(
                            read_video_window(
                                image_source.metadata["source_path"],
                                start=0,
                                steps=int(image_source.first_dim() or episode.state.shape[0]),
                                image_height=data.image_height,
                                image_width=data.image_width,
                            )
                        )
                    else:
                        episode_images.append(image_source)
                for local_start in range(0, int(episode.max_start), batch_size):
                    local_stop = min(local_start + batch_size, int(episode.max_start))
                    starts = range(local_start, local_stop)
                    state = torch.from_numpy(
                        np.stack(
                            [episode.state[start : start + data.history_window].astype(np.float32) for start in starts],
                            axis=0,
                        )
                    ).to(self.device)
                    images = torch.from_numpy(
                        np.stack(
                            [
                                np.stack(
                                    [
                                        array[start : start + data.history_window].astype(np.float32).mean(
                                            axis=0,
                                            keepdims=True,
                                        )
                                        for array in episode_images
                                    ],
                                    axis=0,
                                )
                                / 255.0
                                for start in starts
                            ],
                            axis=0,
                        ).astype(np.float32)
                    ).to(self.device)
                    global_indices = np.arange(offset + local_start, offset + local_stop)
                    prompt_tokens = data.prompt_tokens[global_indices].to(self.device)
                    prompt_mask = data.prompt_mask[global_indices].to(self.device)
                    state = _pad_last_dim(state, int(self.experiment.policy.kwargs.get("max_state_dim", state.shape[-1])))
                    contexts.append(model.prefix_encoder(state, images, prompt_tokens, prompt_mask).detach().cpu())
        model.train()
        return torch.cat(contexts, dim=0)

    def _cache_lazy_prefix_context_for_indices(
        self,
        model: Pi05FlowMatchingActionPolicy,
        data: _LazyWindowData,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        model.eval()
        contexts: list[torch.Tensor] = []
        batch_size = max(1, min(int(self.experiment.trainer.batch_size), int(indices.shape[0])))
        with torch.no_grad():
            for start in range(0, int(indices.shape[0]), batch_size):
                stop = min(start + batch_size, int(indices.shape[0]))
                chunk_indices = indices[start:stop]
                state, images, prompt_tokens, prompt_mask = self._lazy_prefix_batch(data, chunk_indices)
                state = _pad_last_dim(state, int(self.experiment.policy.kwargs.get("max_state_dim", state.shape[-1])))
                contexts.append(model.prefix_encoder(state, images, prompt_tokens, prompt_mask).detach().cpu())
        model.train()
        return torch.cat(contexts, dim=0)

    def _lazy_eval_loss(
        self,
        model: nn.Module,
        data: _LazyWindowData,
        indices: torch.Tensor,
        cached_prefix_context: torch.Tensor | None,
        noise: torch.Tensor,
        time_steps: torch.Tensor,
        source_indices: torch.Tensor | None = None,
    ) -> float:
        model.eval()
        batch_size = max(1, min(int(self.experiment.trainer.batch_size), int(indices.shape[0])))
        weighted_loss = torch.tensor(0.0)
        sample_count = 0
        with torch.no_grad():
            for start in range(0, int(indices.shape[0]), batch_size):
                stop = min(start + batch_size, int(indices.shape[0]))
                chunk_indices = indices[start:stop]
                data_indices = source_indices[chunk_indices] if source_indices is not None else chunk_indices
                target = data.target[data_indices].to(self.device)
                if cached_prefix_context is not None:
                    prefix_context = cached_prefix_context[chunk_indices].to(self.device)
                    state = images = prompt_tokens = prompt_mask = target
                else:
                    state, images, prompt_tokens, prompt_mask = self._lazy_prefix_batch(data, data_indices)
                    state = _pad_last_dim(state, int(self.experiment.policy.kwargs.get("max_state_dim", state.shape[-1])))
                    prefix_context = None
                chunk_noise = noise[start:stop].to(self.device)
                chunk_time = time_steps[start:stop].to(self.device)
                loss = self._flow_loss(
                    model,
                    state,
                    images,
                    prompt_tokens,
                    prompt_mask,
                    target,
                    chunk_noise,
                    chunk_time,
                    prefix_context=prefix_context,
                )
                chunk_count = stop - start
                weighted_loss = weighted_loss + loss.detach().cpu() * chunk_count
                sample_count += chunk_count
        model.train()
        return float((weighted_loss / max(sample_count, 1)).detach().cpu())

    def _eval_loss(
        self,
        model: nn.Module,
        state: torch.Tensor,
        images: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
        target: torch.Tensor,
        noise: torch.Tensor,
        time_steps: torch.Tensor,
        prefix_context: torch.Tensor | None = None,
    ) -> float:
        model.eval()
        with torch.no_grad():
            batch_size = max(1, min(int(self.experiment.trainer.batch_size), int(target.shape[0])))
            weighted_loss = target.new_tensor(0.0)
            sample_count = 0
            for start in range(0, int(target.shape[0]), batch_size):
                stop = min(start + batch_size, int(target.shape[0]))
                if isinstance(_unwrap_model(model), Pi05FlowMatchingActionPolicy):
                    loss = self._flow_loss(
                        model,
                        state[start:stop],
                        images[start:stop],
                        prompt_tokens[start:stop],
                        prompt_mask[start:stop],
                        target[start:stop],
                        noise[start:stop],
                        time_steps[start:stop],
                        prefix_context=prefix_context[start:stop] if prefix_context is not None else None,
                    )
                else:
                    pred = model(state[start:stop], images[start:stop])
                    loss = torch.mean((pred - target[start:stop]) ** 2)
                chunk_count = stop - start
                weighted_loss = weighted_loss + loss.detach() * chunk_count
                sample_count += chunk_count
            loss = weighted_loss / max(sample_count, 1)
        model.train()
        return float(loss.detach().cpu())

    def _flow_loss(
        self,
        model: Pi05FlowMatchingActionPolicy,
        state: torch.Tensor,
        images: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
        target: torch.Tensor,
        noise: torch.Tensor,
        time_steps: torch.Tensor,
        prefix_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        time_expanded = time_steps[:, None, None]
        noisy_actions = time_expanded * noise + (1.0 - time_expanded) * target
        velocity_target = noise - target
        if prefix_context is None:
            velocity_pred = model(state, images, prompt_tokens, prompt_mask, noisy_actions, time_steps)
        else:
            velocity_pred = model(noisy_actions=noisy_actions, timestep=time_steps, prefix_context=prefix_context)
        return torch.mean((velocity_pred - velocity_target) ** 2)

    def _sample_flow_inputs(
        self,
        target: torch.Tensor,
        *,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn(target.shape, generator=generator, device=self.device, dtype=target.dtype)
        alpha = float(self.experiment.policy.kwargs.get("flow_time_beta_alpha", 1.5))
        uniform = torch.rand(target.shape[0], generator=generator, device=self.device, dtype=target.dtype)
        time_steps = uniform.pow(1.0 / alpha) * 0.999 + 0.001
        return noise, time_steps

    def save_model(self, path: str | Path, *, summary: dict[str, Any]) -> None:
        """Save model weights and enough metadata to reload the policy head."""
        if self.model is None:
            raise RuntimeError("cannot save model before train() has run")
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": _unwrap_model(self.model).state_dict(),
                "model_class": type(_unwrap_model(self.model)).__name__,
                "wrapped_model_class": type(self.model).__name__,
                "experiment_id": self.experiment.experiment_id,
                "summary": summary,
                "policy": self.experiment.policy.model_dump(mode="json"),
                "trainer": self.experiment.trainer.model_dump(mode="json"),
            },
            output_path,
        )

    def save_model_state(
        self,
        path: str | Path,
        *,
        step: int,
        metrics: dict[str, Any],
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Save an intermediate step checkpoint from the active training loop."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": _unwrap_model(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
                "model_class": type(_unwrap_model(model)).__name__,
                "wrapped_model_class": type(model).__name__,
                "experiment_id": self.experiment.experiment_id,
                "step": step,
                "metrics": metrics,
                "policy": self.experiment.policy.model_dump(mode="json"),
                "trainer": self.experiment.trainer.model_dump(mode="json"),
            },
            output_path,
        )

    def _training_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        history_window = self.processor.batch_builder.history_window
        action_horizon = self.processor.batch_builder.action_horizon
        max_token_len = int(self.experiment.policy.kwargs.get("max_token_len", 200))
        prompt_tokenizer = _load_prompt_tokenizer(
            backend=str(self.experiment.policy.kwargs.get("prompt_tokenizer_backend", "byte_state_fallback")),
            sentencepiece_model_path=str(self.experiment.policy.kwargs.get("prompt_sentencepiece_model_path", "")),
        )
        states: list[np.ndarray] = []
        image_windows: list[np.ndarray] = []
        prompt_tokens: list[np.ndarray] = []
        prompt_masks: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for episode in self.episodes:
            processed = self.processor.normalize.transform(self.processor.sync.transform(episode))
            if "action" not in processed.streams or "state" not in processed.streams:
                continue
            action = processed.streams["action"].as_array("float32")
            state = processed.streams["state"].as_array("float32")
            image_arrays = [
                processed.streams[name].as_array()
                for name in self.processor.batch_builder.modality_selector.image_streams
                if name in processed.streams
            ]
            if not image_arrays:
                continue
            prompt = _episode_prompt(processed)
            max_start = action.shape[0] - action_horizon + 1
            max_start = min(max_start, state.shape[0] - history_window + 1)
            for image_array in image_arrays:
                max_start = min(max_start, image_array.shape[0] - history_window + 1)
            for start in range(max_start):
                states.append(state[start : start + history_window].astype(np.float32))
                image_windows.append(
                    np.stack([array[start : start + history_window] for array in image_arrays], axis=0).astype(np.float32)
                    / 255.0
                )
                tokens, token_mask = _tokenize_prompt_with_state(
                    prompt,
                    state[start],
                    max_token_len=max_token_len,
                    prompt_tokenizer=prompt_tokenizer,
                )
                prompt_tokens.append(tokens)
                prompt_masks.append(token_mask)
                targets.append(action[start : start + action_horizon].astype(np.float32))
        if not states or not image_windows or not prompt_tokens or not targets:
            raise ValueError("behavior cloning requires at least one valid training window")
        state_np = np.stack(states, axis=0).astype(np.float32)
        image_np = np.stack(image_windows, axis=0).astype(np.float32)
        prompt_np = np.stack(prompt_tokens, axis=0).astype(np.int64)
        prompt_mask_np = np.stack(prompt_masks, axis=0).astype(np.float32)
        target_np = np.stack(targets, axis=0).astype(np.float32)
        return (
            torch.from_numpy(state_np).to(self.device),
            torch.from_numpy(image_np).to(self.device),
            torch.from_numpy(prompt_np).to(self.device),
            torch.from_numpy(prompt_mask_np).to(self.device),
            torch.from_numpy(target_np).to(self.device),
        )

    def _lazy_window_data(self) -> _LazyWindowData:
        history_window = self.processor.batch_builder.history_window
        action_horizon = self.processor.batch_builder.action_horizon
        max_token_len = int(self.experiment.policy.kwargs.get("max_token_len", 200))
        prompt_tokenizer = _load_prompt_tokenizer(
            backend=str(self.experiment.policy.kwargs.get("prompt_tokenizer_backend", "byte_state_fallback")),
            sentencepiece_model_path=str(self.experiment.policy.kwargs.get("prompt_sentencepiece_model_path", "")),
        )
        episodes: list[_WindowEpisodeArrays] = []
        offsets = [0]
        prompt_tokens: list[np.ndarray] = []
        prompt_masks: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        camera_count = 0
        image_height = 0
        image_width = 0
        image_channels = 0
        state_dim = 0
        action_dim = 0
        for episode in self.episodes:
            processed = self.processor.normalize.transform(self.processor.sync.transform(episode))
            if "action" not in processed.streams or "state" not in processed.streams:
                continue
            action = processed.streams["action"].as_array("float32")
            state = processed.streams["state"].as_array("float32")
            image_sources: list[np.ndarray | StreamData] = [
                processed.streams[name] if processed.streams[name].data is None else processed.streams[name].as_array()
                for name in self.processor.batch_builder.modality_selector.image_streams
                if name in processed.streams
            ]
            if not image_sources:
                continue
            max_start = action.shape[0] - action_horizon + 1
            max_start = min(max_start, state.shape[0] - history_window + 1)
            for image_source in image_sources:
                image_steps = image_source.first_dim() if isinstance(image_source, StreamData) else int(image_source.shape[0])
                max_start = min(max_start, int(image_steps or 0) - history_window + 1)
            if max_start < 1:
                continue
            prompt = _episode_prompt(processed)
            for start in range(max_start):
                tokens, token_mask = _tokenize_prompt_with_state(
                    prompt,
                    state[start],
                    max_token_len=max_token_len,
                    prompt_tokenizer=prompt_tokenizer,
                )
                prompt_tokens.append(tokens)
                prompt_masks.append(token_mask)
                targets.append(action[start : start + action_horizon].astype(np.float32))
            episodes.append(
                _WindowEpisodeArrays(
                    state=state.astype(np.float32, copy=False),
                    action=action.astype(np.float32, copy=False),
                    images=image_sources,
                    prompt=prompt,
                    max_start=max_start,
                )
            )
            offsets.append(offsets[-1] + max_start)
            camera_count = len(image_sources)
            if image_sources:
                first_image = image_sources[0]
                image_shape = first_image.shape if not isinstance(first_image, StreamData) else first_image.shape
                image_height = int(image_shape[1])
                image_width = int(image_shape[2])
                image_channels = int(image_shape[3])
            state_dim = int(state.shape[-1])
            action_dim = int(action.shape[-1])
        if not episodes or not targets:
            raise ValueError("behavior cloning requires at least one valid training window")
        return _LazyWindowData(
            episodes=episodes,
            offsets=np.asarray(offsets, dtype=np.int64),
            prompt_tokens=torch.from_numpy(np.stack(prompt_tokens, axis=0).astype(np.int64)),
            prompt_mask=torch.from_numpy(np.stack(prompt_masks, axis=0).astype(np.float32)),
            target=torch.from_numpy(np.stack(targets, axis=0).astype(np.float32)),
            total_windows=len(targets),
            history_window=history_window,
            action_horizon=action_horizon,
            camera_count=camera_count,
            image_height=image_height,
            image_width=image_width,
            image_channels=image_channels,
            state_dim=state_dim,
            action_dim=action_dim,
        )

    def _lazy_prefix_batch(
        self,
        data: _LazyWindowData,
        indices: torch.Tensor | np.ndarray | list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        index_array = np.asarray(indices.detach().cpu().numpy() if isinstance(indices, torch.Tensor) else indices, dtype=np.int64)
        worker_count = max(1, int(self.experiment.trainer.kwargs.get("num_workers", 0) or 1))

        def build_sample(index: int) -> tuple[np.ndarray, np.ndarray]:
            episode_idx = int(np.searchsorted(data.offsets, index, side="right") - 1)
            start = int(index - data.offsets[episode_idx])
            episode = data.episodes[episode_idx]
            state_window = episode.state[start : start + data.history_window].astype(np.float32)
            camera_windows: list[np.ndarray] = []
            for image_source in episode.images:
                if isinstance(image_source, StreamData):
                    camera_windows.append(
                        read_video_window(
                            image_source.metadata["source_path"],
                            start=start,
                            steps=data.history_window,
                            image_height=data.image_height,
                            image_width=data.image_width,
                        )
                    )
                else:
                    camera_windows.append(image_source[start : start + data.history_window])
            mean_windows = [window.astype(np.float32).mean(axis=0, keepdims=True) for window in camera_windows]
            image_window = np.stack(mean_windows, axis=0).astype(np.float32) / 255.0
            return state_window, image_window

        if worker_count > 1 and len(index_array) > 1:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                samples = list(executor.map(build_sample, [int(index) for index in index_array]))
        else:
            samples = [build_sample(int(index)) for index in index_array]
        states = [sample[0] for sample in samples]
        image_windows = [sample[1] for sample in samples]
        state = torch.from_numpy(np.stack(states, axis=0).astype(np.float32)).to(self.device)
        images = torch.from_numpy(np.stack(image_windows, axis=0).astype(np.float32)).to(self.device)
        prompt_tokens = data.prompt_tokens[index_array].to(self.device)
        prompt_mask = data.prompt_mask[index_array].to(self.device)
        return state, images, prompt_tokens, prompt_mask


def _episode_prompt(episode: Episode) -> str:
    if "language" in episode.streams and episode.streams["language"].data:
        return str(episode.streams["language"].data[0])
    return episode.task.instruction


def _load_prompt_tokenizer(*, backend: str, sentencepiece_model_path: str) -> Any:
    if backend in {"", "byte_state_fallback"}:
        return None
    if backend != "sentencepiece":
        raise ValueError(f"unsupported prompt_tokenizer_backend: {backend}")
    if not sentencepiece_model_path:
        raise ValueError("prompt_sentencepiece_model_path is required for sentencepiece tokenization")
    try:
        import sentencepiece as spm
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("sentencepiece is required for prompt_tokenizer_backend=sentencepiece") from exc
    tokenizer = spm.SentencePieceProcessor()
    if not tokenizer.Load(sentencepiece_model_path):
        raise ValueError(f"failed to load sentencepiece model: {sentencepiece_model_path}")
    return tokenizer


def _tokenize_prompt_with_state(
    prompt: str,
    state: np.ndarray,
    *,
    max_token_len: int,
    prompt_tokenizer: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.zeros((max_token_len,), dtype=np.int64)
    mask = np.zeros((max_token_len,), dtype=np.float32)
    if prompt_tokenizer is None:
        prompt_bytes = prompt.encode("utf-8")[: max_token_len]
        values: list[int] = [min(byte + 1, 255) for byte in prompt_bytes]
    else:
        values = [int(token_id) for token_id in prompt_tokenizer.EncodeAsIds(prompt)[:max_token_len]]
    remaining = max_token_len - len(values)
    if remaining > 0:
        values.append(256)
        remaining -= 1
    if remaining > 0:
        clipped = np.clip(state.astype(np.float32), -3.0, 3.0)
        quantized = np.rint((clipped + 3.0) / 6.0 * 254.0).astype(np.int64) + 257
        values.extend(int(value) for value in quantized[:remaining])
    used = min(len(values), max_token_len)
    tokens[:used] = np.asarray(values[:used], dtype=np.int64)
    mask[:used] = 1.0
    return tokens, mask
