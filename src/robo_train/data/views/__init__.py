"""Model-family-specific views over a shared EmbodiedBatch."""

from robo_train.data.views.base import BaseDataView
from robo_train.data.views.policy3d_view import Policy3DDataView
from robo_train.data.views.vla_view import VLADataView
from robo_train.data.views.world_model_view import WorldModelDataView
from robo_train.schema.model_family_training_profile import DataProfile, TrainingProfile

__all__ = [
    "BaseDataView",
    "Policy3DDataView",
    "VLADataView",
    "WorldModelDataView",
    "build_data_view",
]


def build_data_view(profile_or_name: TrainingProfile | str) -> BaseDataView:
    """Create a data view from a profile object or profile name."""
    if isinstance(profile_or_name, TrainingProfile):
        name = str(profile_or_name.data_profile)
    else:
        name = str(profile_or_name)

    if name == DataProfile.VLA.value:
        return VLADataView()
    if name == DataProfile.POLICY_3D.value:
        return Policy3DDataView()
    if name == DataProfile.WORLD_MODEL.value:
        return WorldModelDataView()
    raise KeyError(f"unknown data view {name!r}")
