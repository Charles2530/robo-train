"""Dataset wrapper that uses state(t+1 .. t+H) as the action chunk.

This enables joint→joint training for RoboChallenge Table30v2 datasets whose
original `actions` column is in EEF-pose space (incompatible with the joint
`state` column).  By replacing the action chunk with the *next* joint states
from the same episode we stay in a consistent space, matching the approach
that makes `xiaoyu_Task_A/advantage` reliable.

Episode-boundary handling
--------------------------
Indices that would reach past the episode end are clamped to the last frame of
the episode (identical to how LeRobot's `_get_query_indices` works for the
normal action chunk).

Usage
-----
This dataset is created automatically by `create_torch_dataset` in
`data_loader.py` when `DataConfig.use_next_state_as_action is True`.
Users should not need to instantiate it directly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

log = logging.getLogger(__name__)


def _detect_state_col(repo_id: str) -> str:
    """Return the parquet column name that holds joint state.

    For Table30v2 datasets the column is called ``state``.
    For legacy Agilex datasets it is ``observation.state``.
    """
    info_path = Path(repo_id) / "meta" / "info.json"
    if not info_path.exists():
        return "state"
    info = json.loads(info_path.read_text())
    features = info.get("features", {})
    if "observation.state" in features:
        return "observation.state"
    return "state"


class NextStateAsActionDataset(LeRobotDataset):
    """LeRobot dataset that replaces ``actions`` with ``state(t+1..t+H)``.

    Parameters
    ----------
    repo_id:
        Path / HuggingFace repo-id of the dataset, forwarded to
        :class:`~lerobot.common.datasets.lerobot_dataset.LeRobotDataset`.
    action_horizon:
        Number of future frames to use as the action chunk (``H``).
    state_col:
        Name of the parquet column that contains the joint state vector.
        Auto-detected from ``meta/info.json`` when *None*.
    **kwargs:
        Forwarded verbatim to :class:`LeRobotDataset`.  Pass ``episodes``,
        ``image_transforms``, ``tolerance_s``, ``video_backend`` etc. here.
    """

    def __init__(
        self,
        repo_id: str,
        action_horizon: int,
        *,
        state_col: str | None = None,
        **kwargs,
    ):
        # Do NOT pass delta_timestamps — we build the action chunk ourselves.
        kwargs.pop("delta_timestamps", None)
        super().__init__(repo_id, delta_timestamps={}, **kwargs)

        self._action_horizon = action_horizon
        self._state_col = state_col or _detect_state_col(repo_id)

        # Validate that the column exists in the dataset.
        if self._state_col not in self.hf_dataset.column_names:
            available = [
                c for c in self.hf_dataset.column_names
                if "state" in c.lower()
            ]
            raise ValueError(
                f"State column '{self._state_col}' not found in dataset "
                f"{repo_id}.  Available state-like columns: {available}"
            )

        log.info(
            "NextStateAsActionDataset: repo=%s  state_col=%s  horizon=%d",
            repo_id,
            self._state_col,
            self._action_horizon,
        )

    # ------------------------------------------------------------------
    # Core override
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:  # type: ignore[override]
        # Fetch current frame (videos + scalar features).
        item = super().__getitem__(idx)

        # Resolve episode boundaries.
        ep_idx = item["episode_index"].item()
        ep_start: int = self.episode_data_index["from"][ep_idx].item()
        ep_end: int = self.episode_data_index["to"][ep_idx].item()

        # Build indices t+1, t+2, ..., t+H clamped to [ep_start, ep_end-1].
        next_indices = [
            max(ep_start, min(ep_end - 1, idx + k))
            for k in range(1, self._action_horizon + 1)
        ]

        # Fetch the state column for those indices from the HF dataset.
        # hf_dataset.select() returns a Dataset slice; indexing by column
        # yields a list of tensors (one per row).
        state_rows = self.hf_dataset.select(next_indices)[self._state_col]
        # state_rows is a list of 1-D tensors, shape each: (state_dim,)
        action_chunk = torch.stack(state_rows, dim=0)  # (H, state_dim)

        # Overwrite whatever action the dataset returned.
        item["actions"] = action_chunk

        return item
