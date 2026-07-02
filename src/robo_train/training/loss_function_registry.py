"""Registry for named loss functions."""

from collections.abc import Callable
from typing import Any

from robo_train.schema.model_family_training_profile import LossProfile
from robo_train.training.model_family_loss_functions import (
    compute_policy3d_bc_loss,
    compute_vla_bc_loss,
    compute_world_model_loss,
)

LossFn = Callable[[dict[str, Any], dict[str, Any]], dict[str, float]]


class LossFunctionRegistry:
    """Small name-to-loss registry."""

    def __init__(self) -> None:
        self._registry: dict[str, LossFn] = {}

    def register(self, name: str, loss_fn: LossFn) -> None:
        """Register a loss function by profile name."""
        normalized = name.strip()
        if not normalized:
            raise ValueError("loss profile name must be non-empty")
        self._registry[normalized] = loss_fn

    def compute(self, name: LossProfile | str, prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, float]:
        """Compute a registered loss profile."""
        normalized = str(name.value if isinstance(name, LossProfile) else name)
        if normalized not in self._registry:
            known = ", ".join(sorted(self._registry)) or "<none>"
            raise KeyError(f"unknown loss profile {normalized!r}; known profiles: {known}")
        return self._registry[normalized](prediction, target)

    @property
    def names(self) -> list[str]:
        """Return registered loss profile names."""
        return sorted(self._registry)


DEFAULT_LOSS_FUNCTION_REGISTRY = LossFunctionRegistry()
DEFAULT_LOSS_FUNCTION_REGISTRY.register(LossProfile.VLA_BC.value, compute_vla_bc_loss)
DEFAULT_LOSS_FUNCTION_REGISTRY.register(LossProfile.POLICY_3D_BC.value, compute_policy3d_bc_loss)
DEFAULT_LOSS_FUNCTION_REGISTRY.register(LossProfile.WORLD_MODEL.value, compute_world_model_loss)


def compute_loss_profile(
    loss_profile: LossProfile | str, prediction: dict[str, Any], target: dict[str, Any]
) -> dict[str, float]:
    """Compute a loss using the default registry."""
    return DEFAULT_LOSS_FUNCTION_REGISTRY.compute(loss_profile, prediction, target)
