"""Processor pipeline from Episode IR to model-ready batches."""

from robo_train.data.processors.embodied_batch_builder import EmbodiedBatchBuilder, EmbodiedBatch
from robo_train.data.processors.episode_modality_selection import EpisodeModalitySelector
from robo_train.data.processors.episode_stream_normalization import EpisodeStreamNormalizer
from robo_train.data.processors.episode_timestamp_alignment import EpisodeTimestampAligner
from robo_train.schema.episode import Episode


class EpisodeProcessorPipeline:
    """Composable sync, normalization, modality selection, and batch building."""

    def __init__(
        self,
        sync: EpisodeTimestampAligner,
        normalize: EpisodeStreamNormalizer,
        batch_builder: EmbodiedBatchBuilder,
    ) -> None:
        self.sync = sync
        self.normalize = normalize
        self.batch_builder = batch_builder

    @classmethod
    def default(cls, history_window: int = 8, action_horizon: int = 8, policy_fps: float = 20.0) -> "EpisodeProcessorPipeline":
        """Create the default lightweight processor pipeline."""
        selector = EpisodeModalitySelector()
        return cls(
            sync=EpisodeTimestampAligner(policy_fps=policy_fps),
            normalize=EpisodeStreamNormalizer(),
            batch_builder=EmbodiedBatchBuilder(
                history_window=history_window,
                action_horizon=action_horizon,
                modality_selector=selector,
            ),
        )

    def fit(self, episodes: list[Episode]) -> None:
        """Fit processor state from episodes."""
        synced = [self.sync.transform(episode) for episode in episodes]
        self.normalize.fit(synced)

    def transform(self, episodes: list[Episode]) -> EmbodiedBatch:
        """Transform episodes into one model-ready batch."""
        processed = [self.normalize.transform(self.sync.transform(episode)) for episode in episodes]
        return self.batch_builder.build(processed)
