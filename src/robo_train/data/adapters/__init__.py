"""Dataset adapters that map external formats to Universal Embodied IR."""

from robo_train.data.adapters.base_adapter import BaseAdapter
from robo_train.data.adapters.lerobot_adapter import LeRobotAdapter
from robo_train.data.adapters.registry import ADAPTER_REGISTRY, AdapterRegistry
from robo_train.data.adapters.synthetic_episode_adapter import SyntheticAdapter

__all__ = ["ADAPTER_REGISTRY", "AdapterRegistry", "BaseAdapter", "LeRobotAdapter", "SyntheticAdapter"]
