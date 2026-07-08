from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from pathlib import Path
from typing import Callable


class ValueLerobotDataset(LeRobotDataset):
    """LeRobot dataset for value model training: reads raw frames with episode metadata, no timestep-difference."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        delta_timestamps: dict[list[float]] | None = None,
        tolerance_s: float = 1e-4,
        revision: str | None = None,
        force_cache_sync: bool = False,
        download_videos: bool = True,
        video_backend: str | None = 'pyav',
    ):
        super().__init__(
            repo_id,
            root,
            episodes,
            image_transforms,
            delta_timestamps,
            tolerance_s,
            revision,
            force_cache_sync,
            download_videos,
            video_backend,
        )
        self.ep_idx_to_arr_idx = {ep_idx: arr_idx for arr_idx, ep_idx in enumerate(episodes)} if episodes else {}

    def __getitem__(self, idx: int) -> dict:
        item = self.hf_dataset[idx]
        ep_idx = item["episode_index"].item()

        episode_level_dict = {}
        episode_level_dict['episode_length'] = self.meta.episodes[ep_idx]["length"]
        episode_level_dict['remaining_frames'] = float(self.meta.episodes[ep_idx]["length"] - item["frame_index"].item())

        if self.delta_indices is not None:
            arr_idx = self.ep_idx_to_arr_idx.get(ep_idx, ep_idx) if self.episodes else ep_idx
            query_indices, padding = self._get_query_indices(idx, arr_idx)
            query_result = self._query_hf_dataset(query_indices)
            episode_level_dict = {**episode_level_dict, **padding}
            for key, val in query_result.items():
                episode_level_dict[key] = val

        task_idx = item["task_index"].item()
        episode_level_dict["task"] = self.meta.tasks[task_idx]

        if len(self.meta.video_keys) > 0:
            query_indices = None
            if self.delta_indices is not None:
                arr_idx = self.ep_idx_to_arr_idx.get(ep_idx, ep_idx) if self.episodes else ep_idx
                query_indices, _ = self._get_query_indices(idx, arr_idx)
            current_ts = item["timestamp"].item()
            query_timestamps = self._get_query_timestamps(current_ts, query_indices)
            video_frames = self._query_videos(query_timestamps, ep_idx)
            item = {**video_frames, **item}

        if self.image_transforms is not None:
            for cam in self.meta.camera_keys:
                item[cam] = self.image_transforms(item[cam])

        return {**item, **episode_level_dict}
