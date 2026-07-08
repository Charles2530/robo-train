from collections.abc import Iterator, Sequence
import logging
import multiprocessing
import os
import pathlib
import time
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
from lerobot.common.datasets.lerobot_dataset import MultiLeRobotDataset
import numpy as np
import torch

import openpi.models.model as _model
import openpi.training.config as _config
import openpi.training.debug_timing as _debug_timing
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms
from openpi.training.advantage_dataset import AdvantageLerobotDataset
from openpi.training.value_dataset import ValueLerobotDataset
from openpi.training.next_state_dataset import NextStateAsActionDataset

T_co = TypeVar("T_co", covariant=True)


def _video_backend() -> str:
    return os.environ.get("OPENPI_VIDEO_BACKEND", "pyav")


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def _joint_delta_action_mask(state_dim: int) -> tuple[bool, ...]:
    """Build DeltaActions mask for single-arm (7) or dual-arm ALOHA (14) joint state."""
    if state_dim == 7:
        return _transforms.make_bool_mask(6, -1)
    if state_dim == 14:
        return _transforms.make_bool_mask(6, -1, 6, -1)
    return tuple([True] * state_dim)


def _ensure_norm_stats_joint_action(repo_id: str, action_dim: int) -> None:
    """Generate norm_stats.json for joint→joint datasets.

    When use_next_state_as_action=True the action chunk is composed of joint
    states, so both ``state`` and ``actions`` share the same distribution.
    We derive ``actions`` norm-stats from the ``state`` column in
    ``meta/stats.json`` and pad/truncate to *action_dim*.
    """
    import json as _json
    import openpi.shared.normalize as _normalize

    root = pathlib.Path(repo_id)
    norm_path = root / "norm_stats.json"

    # Check if a valid joint norm_stats already exists.
    if norm_path.exists():
        try:
            stats = _normalize.load(root)
            if (
                "state" in stats
                and "actions" in stats
                and stats["actions"].mean.shape[-1] == action_dim
                # Verify actions and state share the same values (joint mode).
                and np.allclose(
                    stats["actions"].mean[:stats["state"].mean.shape[0]],
                    stats["state"].mean,
                    atol=1e-6,
                )
            ):
                return  # Already correct joint norm_stats.
        except Exception:
            pass

    meta_stats_path = root / "meta" / "stats.json"
    if not meta_stats_path.exists():
        raise FileNotFoundError(
            f"Cannot generate joint norm_stats: missing {meta_stats_path}"
        )

    raw = _json.loads(meta_stats_path.read_text())
    if "state" not in raw:
        raise KeyError(f"'state' key missing from {meta_stats_path}")

    state_raw = raw["state"]

    def _pad(values: list, dim: int, pad_val: float = 0.0) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape[-1] >= dim:
            return arr[..., :dim]
        pad = [(0, 0)] * arr.ndim
        pad[-1] = (0, dim - arr.shape[-1])
        return np.pad(arr, pad, constant_values=pad_val)

    joint_stats = _normalize.NormStats(
        mean=_pad(state_raw["mean"], action_dim),
        std=_pad(state_raw["std"], action_dim),
        q01=_pad(state_raw["q01"], action_dim),
        q99=_pad(state_raw["q99"], action_dim),
    )

    # Compute state norm_stats (may already be in the file).
    state_dim = len(state_raw["mean"])
    state_stats = _normalize.NormStats(
        mean=_pad(state_raw["mean"], action_dim),
        std=_pad(state_raw["std"], action_dim),
        q01=_pad(state_raw["q01"], action_dim),
        q99=_pad(state_raw["q99"], action_dim),
    )

    _normalize.save(root, {"state": state_stats, "actions": joint_stats})
    logging.info(
        "Generated joint norm_stats (state dim=%d → padded to action_dim=%d): %s",
        state_dim,
        action_dim,
        norm_path,
    )


def _ensure_norm_stats_joint_delta_action(
    repo_id: str,
    action_dim: int,
    action_horizon: int,
    *,
    sample_size: int = 4096,
) -> None:
    """Generate norm_stats_joint_delta.json for joint→joint + delta-action training.

    ``state`` stats come from ``meta/stats.json`` (absolute joint positions).
    ``actions`` stats are estimated by sampling ``state(t+1..t+H)`` and applying
    :class:`~openpi.transforms.DeltaActions` (joint dims minus ``state(t)``).
    """
    import json as _json
    import openpi.shared.normalize as _normalize

    root = pathlib.Path(repo_id)
    norm_filename = "norm_stats_joint_delta.json"
    norm_path = root / norm_filename

    if norm_path.exists():
        try:
            stats = _normalize.load(root, filename=norm_filename)
            if (
                "state" in stats
                and "actions" in stats
                and stats["actions"].mean.shape[-1] == action_dim
            ):
                return
        except Exception:
            pass

    meta_stats_path = root / "meta" / "stats.json"
    if not meta_stats_path.exists():
        raise FileNotFoundError(
            f"Cannot generate joint delta norm_stats: missing {meta_stats_path}"
        )

    raw = _json.loads(meta_stats_path.read_text())
    if "state" not in raw:
        raise KeyError(f"'state' key missing from {meta_stats_path}")

    state_raw = raw["state"]
    state_dim = len(state_raw["mean"])

    def _pad(values: list, dim: int, pad_val: float = 0.0) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape[-1] >= dim:
            return arr[..., :dim]
        pad = [(0, 0)] * arr.ndim
        pad[-1] = (0, dim - arr.shape[-1])
        return np.pad(arr, pad, constant_values=pad_val)

    state_stats = _normalize.NormStats(
        mean=_pad(state_raw["mean"], action_dim),
        std=_pad(state_raw["std"], action_dim),
        q01=_pad(state_raw["q01"], action_dim),
        q99=_pad(state_raw["q99"], action_dim),
    )

    logging.info(
        "Computing joint delta norm stats (sampling up to %d frames): %s",
        sample_size,
        norm_path,
    )
    dataset = NextStateAsActionDataset(
        repo_id=repo_id,
        action_horizon=action_horizon,
        tolerance_s=0.1,
        video_backend=_video_backend(),
    )
    delta_transform = _transforms.DeltaActions(_joint_delta_action_mask(state_dim))

    action_running = _normalize.RunningStats()
    rng = np.random.default_rng(42)
    n = min(sample_size, len(dataset))
    indices = rng.choice(len(dataset), size=n, replace=False)

    for idx in indices:
        item = dataset[int(idx)]
        state = np.asarray(item["state"], dtype=np.float64)
        actions = np.asarray(item["actions"], dtype=np.float64)
        item = delta_transform({"state": state, "actions": actions})
        actions = _transforms.pad_to_dim(item["actions"], action_dim, axis=-1)
        action_running.update(actions)

    _normalize.save(
        root,
        {
            "state": state_stats,
            "actions": action_running.get_statistics(),
        },
        filename=norm_filename,
    )
    logging.info("Generated joint delta norm_stats: %s", norm_path)


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    repo_ids = data_config.repo_ids

    # ------------------------------------------------------------------
    # joint→joint mode: replace action chunk with state(t+1..t+H)
    # ------------------------------------------------------------------
    if getattr(data_config, "use_next_state_as_action", False):
        if repo_ids is not None:
            raise ValueError(
                "use_next_state_as_action does not support repo_ids (multi-dataset). "
                "Use a single repo_id."
            )
        if repo_id is None or repo_id == "fake":
            raise ValueError("use_next_state_as_action requires a real repo_id.")

        use_delta = getattr(data_config, "use_delta_joint_actions", False)
        if use_delta:
            _ensure_norm_stats_joint_delta_action(repo_id, model_config.action_dim, action_horizon)
        else:
            _ensure_norm_stats_joint_action(repo_id, model_config.action_dim)

        dataset = NextStateAsActionDataset(
            repo_id=repo_id,
            action_horizon=action_horizon,
            tolerance_s=0.1,
            video_backend=_video_backend(),
        )
        if data_config.prompt_from_task:
            dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
            transforms = [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)]
            dataset = TransformedDataset(dataset, transforms)
        return dataset

    if repo_ids is not None:
        # Multi-dataset mode: use MultiLeRobotDataset.
        dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_ids[0])
        delta_timestamps = {
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        }
        dataset = MultiLeRobotDataset(
            repo_ids,
            delta_timestamps=delta_timestamps,
            tolerances_s=dict.fromkeys(repo_ids, 0.1),
            video_backend=_video_backend(),
        )
        if data_config.prompt_from_task:
            # Each sub-dataset already translates task_index → task string in __getitem__.
            # Use the pre-translated "task" field directly to avoid cross-dataset task_index collisions.
            transforms = [_transforms.PromptFromTaskField()]
            if data_config.speed_thresholds:
                transforms.append(_transforms.AppendSpeedToPrompt(data_config.speed_thresholds))
            if data_config.prompt_dropout:
                transforms.append(_transforms.PromptConditioningDropout(**data_config.prompt_dropout))
            dataset = TransformedDataset(dataset, transforms)
        return dataset

    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
        tolerance_s=0.1,
        video_backend=_video_backend(),
    )

    if data_config.prompt_from_task:
        transforms = [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)]
        if data_config.speed_thresholds:
            transforms.append(_transforms.AppendSpeedToPrompt(data_config.speed_thresholds))
        if data_config.prompt_dropout:
            transforms.append(_transforms.PromptConditioningDropout(**data_config.prompt_dropout))
        dataset = TransformedDataset(dataset, transforms)

    return dataset

def create_advantage_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    config: _config.TrainConfig = None,
) -> Dataset:
    """Create LeRobot dataset for advantage estimator (progress/value) training."""
    split = getattr(config, "split", "all") or "all"
    repo_ids = data_config.repo_ids

    if repo_ids is not None:
        sub_datasets = []
        for rid in repo_ids:
            meta = lerobot_dataset.LeRobotDatasetMetadata(rid)
            ds = AdvantageLerobotDataset(
                repo_id=rid,
                episodes=episodes_split_through_task(rid, split_type=split, shuffle=False),
                delta_timestamps={
                    key: [t / meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
                },
                tolerance_s=0.1,
                video_backend=_video_backend(),
            )
            sub_datasets.append(ds)
        dataset = torch.utils.data.ConcatDataset(sub_datasets)
        if data_config.prompt_from_task:
            dataset = TransformedDataset(dataset, [_transforms.PromptFromTaskField()])
        return dataset

    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)
    
   
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    dataset = AdvantageLerobotDataset(
        repo_id=repo_id,
        episodes=episodes_split_through_task(repo_id, split_type=split, shuffle=False),
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
        tolerance_s=0.1,
        video_backend=_video_backend(),
    )
    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_value_torch_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    model_config: _model.BaseModelConfig,
    config: _config.TrainConfig = None,
) -> Dataset:
    """Create LeRobot dataset for value model training (no timestep-difference)."""
    split = getattr(config, "split", "all") or "all"
    repo_ids = data_config.repo_ids
    exclude_tasks = set(data_config.exclude_tasks) if data_config.exclude_tasks else None

    if repo_ids is not None:
        sub_datasets = []
        for rid in repo_ids:
            meta = lerobot_dataset.LeRobotDatasetMetadata(rid)
            episodes = episodes_split_through_task(rid, split_type=split, shuffle=False)
            if exclude_tasks:
                episodes = _filter_episodes(meta, episodes, exclude_tasks)
            logging.info(f"Value dataset {rid}: {len(episodes)} episodes after filtering")
            ds = ValueLerobotDataset(
                repo_id=rid,
                episodes=episodes,
                delta_timestamps={
                    key: [t / meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
                },
                tolerance_s=0.1,
                video_backend=_video_backend(),
            )
            sub_datasets.append(ds)
        dataset = torch.utils.data.ConcatDataset(sub_datasets)
        if data_config.prompt_from_task:
            dataset = TransformedDataset(dataset, [_transforms.PromptFromTaskField()])
        return dataset

    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    episodes = episodes_split_through_task(repo_id, split_type=split, shuffle=False)
    if exclude_tasks:
        episodes = _filter_episodes(dataset_meta, episodes, exclude_tasks)
        logging.info(f"Value dataset {repo_id}: {len(episodes)} episodes after filtering")
    dataset = ValueLerobotDataset(
        repo_id=repo_id,
        episodes=episodes,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(action_horizon)] for key in data_config.action_sequence_keys
        },
        tolerance_s=0.1,
        video_backend=_video_backend(),
    )
    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def _filter_episodes(
    meta: lerobot_dataset.LeRobotDatasetMetadata,
    episodes: list[int],
    exclude_tasks: set[str],
) -> list[int]:
    """Remove episodes whose task string is in exclude_tasks."""
    return [
        ep for ep in episodes
        if not any(t in exclude_tasks for t in meta.episodes[ep]["tasks"])
    ]


def episodes_split_through_task(repo_id: str, split_ratio: float = 0.9, split_type: str = "train", shuffle: bool = False, random_seed: int = 42) -> list[int]:
    """Split the episodes by task."""
    assert split_type in ['all', "train", "val"], f"Invalid split type '{split_type}'. Must be 'all', 'train' or 'val'."
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id)
    episodes_meta = dataset_meta.episodes
    episodes_index = [key for key in episodes_meta.keys()]
    # tasks = [episodes_meta[idx]["tasks"] for idx in episodes_index]
    if split_type == "all":
        return episodes_index
    else:
        episodes_index_dict = {}
        for idx in episodes_index:
            task = episodes_meta[idx]["tasks"]
            task = ''.join(task)
            if task not in episodes_index_dict.keys():
                episodes_index_dict[task] = []
            episodes_index_dict[task].append(idx)
        train_episodes = []
        val_episodes = []
        for task in episodes_index_dict.keys():
            length = len(episodes_index_dict[task])
            train_length = int(length * split_ratio)
            train_episodes.extend(episodes_index_dict[task][:train_length])
            val_episodes.extend(episodes_index_dict[task][train_length:])
        if split_type == "train":
            return train_episodes
        else:
            return val_episodes


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
    """
    # Pre-generate delta norm stats if needed.  Must happen BEFORE config.data.create()
    # because create() calls _load_norm_stats() which reads the file from disk.
    if (
        getattr(config.data, "use_delta_joint_actions", False)
        and getattr(config.data, "use_next_state_as_action", False)
        and getattr(config.data, "repo_id", None)
    ):
        _ensure_norm_stats_joint_delta_action(
            config.data.repo_id,
            config.model.action_dim,
            config.model.action_horizon,
        )

    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if data_config.rlds_data_dir is not None:
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        config=config,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    config: _config.TrainConfig = None,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
        config: Full train config; used when advantage_estimator=True to create advantage dataset.
    """
    if config is not None and getattr(config, "value_estimator", False):
        dataset = create_value_torch_dataset(data_config, action_horizon, model_config, config)
    elif config is not None and getattr(config, "advantage_estimator", False):
        dataset = create_advantage_torch_dataset(data_config, action_horizon, model_config, config)
    else:
        dataset = create_torch_dataset(data_config, action_horizon, model_config)
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)
    dataset = _debug_timing.wrap_dataset(dataset)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: If provided, determines the number of returned batches. If the
                number is larger than the number of batches in the dataset, the data loader
                will loop over the dataset. If not provided, will iterate over the dataset
                indefinitely.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            batch_size=local_batch_size,
            shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
            sampler=sampler,
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=_collate_fn,
            worker_init_fn=_worker_init_fn,
            drop_last=True,
            generator=generator,
            # djy add
            prefetch_factor=1
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    t_wait = time.perf_counter() if _debug_timing.enabled() else 0.0
                    batch = next(data_iter)
                    wait_ms = (time.perf_counter() - t_wait) * 1000 if _debug_timing.enabled() else 0.0
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                t_shard = time.perf_counter() if _debug_timing.enabled() else 0.0
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    batch = jax.tree.map(
                        lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch
                    )
                else:
                    batch = jax.tree.map(torch.as_tensor, batch)
                if _debug_timing.enabled():
                    shard_ms = (time.perf_counter() - t_shard) * 1000
                    _debug_timing.reset_batch_timing()
                    _debug_timing.set_batch_timing(n=num_items, wait=wait_ms, shard=shard_ms)
                yield batch


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
    if _debug_timing.enabled():
        import openpi.training.debug_timing as dt

        dt._tls.worker_id = worker_id  # noqa: SLF001
        dt.patch_lerobot_dataset()


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader):
        self._data_config = data_config
        self._data_loader = data_loader

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            if _debug_timing.enabled():
                t_parse = time.perf_counter()
            observation = _model.Observation.from_dict(batch)
            actions = batch["actions"]
            if _debug_timing.enabled():
                parse_ms = (time.perf_counter() - t_parse) * 1000
                timing = _debug_timing.get_batch_timing()
                _debug_timing.set_batch_timing(parse=parse_ms)
                _debug_timing.log_fetch(
                    int(timing.get("n", 0)),
                    wait=float(timing.get("wait", 0.0)),
                    shard=float(timing.get("shard", 0.0)),
                    parse=parse_ms,
                )
            yield observation, actions
