"""Base data view contracts."""

from abc import ABC, abstractmethod
from typing import Any

from robo_train.data.processors.embodied_batch_builder import EmbodiedBatch


class BaseDataView(ABC):
    """Converts one `EmbodiedBatch` into model-family-specific inputs."""

    name: str

    @abstractmethod
    def build(self, batch: EmbodiedBatch) -> dict[str, Any]:
        """Build a view dictionary for a model family."""
