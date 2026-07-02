"""Processors that transform IR episodes into model batches."""

from robo_train.data.processors.embodied_batch_builder import EmbodiedBatchBuilder, EmbodiedBatch
from robo_train.data.processors.episode_processor_pipeline import EpisodeProcessorPipeline

__all__ = ["EmbodiedBatchBuilder", "EmbodiedBatch", "EpisodeProcessorPipeline"]
