"""In-process step trainer for lightweight training verification."""

from __future__ import annotations

import time
from typing import Any, Callable

from robo_train.data.processors.episode_processor_pipeline import EpisodeProcessorPipeline
from robo_train.schema.episode import Episode
from robo_train.schema.experiment_config import ExperimentConfig
from robo_train.training.models.policy import UnifiedEmbodiedPolicy


ProgressCallback = Callable[[dict[str, Any]], None]


class InProcessStepTrainer:
    """Run a real step loop over processed episodes in the current process."""

    def __init__(
        self,
        *,
        policy: UnifiedEmbodiedPolicy,
        processor: EpisodeProcessorPipeline,
        episodes: list[Episode],
        experiment: ExperimentConfig,
    ) -> None:
        self.policy = policy
        self.processor = processor
        self.episodes = episodes
        self.experiment = experiment

    def train(self, *, num_steps: int, log_interval: int, progress_callback: ProgressCallback | None = None) -> dict[str, Any]:
        """Fit processors once, then execute ``num_steps`` forward-training steps."""
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        if log_interval < 1:
            raise ValueError("log_interval must be positive")

        self.processor.fit(self.episodes)
        batch = self.processor.transform(self.episodes)
        started_at = time.perf_counter()
        last_metrics: dict[str, Any] = {}
        progress: list[dict[str, Any]] = []
        for step in range(1, num_steps + 1):
            output = self.policy.forward(batch)
            last_metrics = {
                "step": step,
                "episodes": len(self.episodes),
                "loss": float(output["loss"]),
                "action_loss": float(output["action_loss"]),
                "world_action_loss": float(output["world_action_loss"]),
                "stage_advantage_loss": float(output["stage_advantage_loss"]),
                "safety_loss": float(output["safety_loss"]),
            }
            if step == 1 or step == num_steps or step % log_interval == 0:
                elapsed = time.perf_counter() - started_at
                event = {
                    **last_metrics,
                    "num_steps": num_steps,
                    "elapsed_seconds": elapsed,
                    "steps_per_second": step / elapsed if elapsed > 0 else 0.0,
                }
                progress.append(event)
                if progress_callback is not None:
                    progress_callback(event)

        elapsed = time.perf_counter() - started_at
        summary = {
            **last_metrics,
            "steps_completed": num_steps,
            "elapsed_seconds": elapsed,
            "steps_per_second": num_steps / elapsed if elapsed > 0 else 0.0,
            "progress": progress,
            "experiment_id": self.experiment.experiment_id,
            "algorithm": self.experiment.trainer.algorithm,
            "datasets": self.experiment.dataset_ids,
            "policy_type": self.experiment.policy.policy_type,
        }
        return summary
