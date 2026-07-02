"""Model-family-specific training loss functions."""

from __future__ import annotations

from typing import Any

import numpy as np

from robo_train.training.numeric_loss_primitives import mse


def compute_vla_bc_loss(prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, float]:
    """Compute a simple VLA behavior-cloning loss."""
    action_loss = mse(np.asarray(prediction["pred_actions"]), np.asarray(target["actions"]))
    language_conditioning_loss = float(target.get("language_conditioning_loss", 0.0))
    return {
        "loss": float(action_loss + 0.01 * language_conditioning_loss),
        "action_loss": float(action_loss),
        "language_conditioning_loss": language_conditioning_loss,
    }


def compute_policy3d_bc_loss(prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, float]:
    """Compute action and geometry consistency losses for 3D policies."""
    action_loss = mse(np.asarray(prediction["pred_actions"]), np.asarray(target["actions"]))
    geometry_loss = mse(np.asarray(prediction["point_features"]), np.asarray(target["point_cloud"]))
    return {
        "loss": float(action_loss + 0.1 * geometry_loss),
        "action_loss": float(action_loss),
        "geometry_consistency_loss": float(geometry_loss),
    }


def compute_world_model_loss(prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, float]:
    """Compute action and future-prediction losses for world-model training."""
    action_loss = mse(np.asarray(prediction["pred_actions"]), np.asarray(target["actions"]))
    future_loss = mse(np.asarray(prediction["future_latent"]), np.asarray(target["future_state_target"]))
    return {
        "loss": float(action_loss + 0.5 * future_loss),
        "action_loss": float(action_loss),
        "future_prediction_loss": float(future_loss),
    }
