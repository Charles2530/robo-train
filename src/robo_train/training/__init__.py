"""Training infrastructure for the data-first MVP."""

from robo_train.training.policy_factory_registry import PolicyFactoryRegistry, build_policy_from_config
from robo_train.training.training_checkpoint_artifacts import CheckpointMetadata, TrainingArtifact
from robo_train.training.in_process_step_trainer import InProcessStepTrainer
from robo_train.training.loss_function_registry import compute_loss_profile
from robo_train.training.mock_epoch_trainer import MockTrainer
from robo_train.training.torch_behavior_cloning_trainer import TorchBehaviorCloningTrainer

__all__ = [
    "PolicyFactoryRegistry",
    "CheckpointMetadata",
    "InProcessStepTrainer",
    "MockTrainer",
    "TorchBehaviorCloningTrainer",
    "TrainingArtifact",
    "build_policy_from_config",
    "compute_loss_profile",
]
