"""LeRobot parquet dataset adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from robo_train.data.adapters.base_adapter import BaseAdapter
from robo_train.data.adapters.registry import ADAPTER_REGISTRY
from robo_train.schema.action_semantics import ActionSemantics
from robo_train.schema.episode import Episode
from robo_train.schema.robot_card import EmbodimentType, RobotCard
from robo_train.schema.scene_card import SceneCard
from robo_train.schema.sensor_stream import StreamData, StreamType
from robo_train.schema.task_card import TaskCard


class LeRobotAdapter(BaseAdapter):
    """Convert a small LeRobot parquet subset into Episode IR."""

    def __init__(
        self,
        *,
        max_episodes: int | None = None,
        max_steps: int | None = None,
        image_height: int = 16,
        image_width: int = 16,
        action_dim: int | None = None,
        action_representation: str = "eef_absolute_pose_gripper",
        control_mode: str = "absolute",
        robot_family: str = "unknown",
        task_family: str = "unknown",
        dataset_id: str = "lerobot_dataset",
        prompt: str | None = None,
        fps: float | None = None,
        image_map: dict[str, str] | None = None,
        label_source: str = "action",
        use_next_state_as_action: bool = False,
        use_delta_joint_actions: bool = False,
        action_horizon: int = 8,
        load_video_data: bool = True,
    ) -> None:
        self.max_episodes = max_episodes
        self.max_steps = max_steps
        self.image_height = image_height
        self.image_width = image_width
        self.action_dim = action_dim
        self.action_representation = action_representation
        self.control_mode = control_mode
        self.robot_family = robot_family
        self.task_family = task_family
        self.dataset_id = dataset_id
        self.prompt = prompt
        self.fps = fps
        self.image_map = image_map or {}
        self.label_source = label_source
        self.use_next_state_as_action = use_next_state_as_action
        self.use_delta_joint_actions = use_delta_joint_actions
        self.action_horizon = action_horizon
        self.load_video_data = load_video_data

    def to_ir(self, source: Any) -> list[Episode]:
        """Read LeRobot parquet episodes from a dataset directory."""
        root = Path(source["path"] if isinstance(source, dict) else source)
        if not root.exists():
            raise FileNotFoundError(f"LeRobot dataset path does not exist: {root}")
        info = _load_json(root / "meta" / "info.json")
        task_by_index = _load_tasks(root / "meta" / "tasks.jsonl")
        fps = float(self.fps or info.get("fps") or 20.0)
        parquet_files = sorted((root / "data").glob("chunk-*/episode_*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"no LeRobot parquet episodes found under {root / 'data'}")

        episodes: list[Episode] = []
        selected_files = parquet_files[: self.max_episodes] if self.max_episodes is not None else parquet_files
        for parquet_path in selected_files:
            episodes.append(self._read_episode(parquet_path, task_by_index=task_by_index, fps=fps, root=root))
        return episodes

    def from_ir(self, episodes: list[Episode], output_path: Path) -> None:
        """Export is intentionally not implemented for the training smoke path."""
        raise NotImplementedError("LeRobotAdapter currently supports reading parquet episodes only.")

    def _read_episode(
        self,
        parquet_path: Path,
        *,
        task_by_index: dict[int, str],
        fps: float,
        root: Path,
    ) -> Episode:
        df = pd.read_parquet(parquet_path)
        if self.max_steps is not None:
            df = df.head(self.max_steps)
        if df.empty:
            raise ValueError(f"empty LeRobot episode: {parquet_path}")
        state = np.stack(df["state"].to_numpy()).astype(np.float32)
        actions = self._action_labels(df, state)
        if self.action_dim is not None:
            actions = _pad_or_trim(actions, self.action_dim)
        timestamps = df["timestamp"].astype(float).round(6).tolist() if "timestamp" in df else (np.arange(len(df)) / fps).tolist()
        episode_index = int(df["episode_index"].iloc[0]) if "episode_index" in df else _episode_index(parquet_path)
        task_index = int(df["task_index"].iloc[0]) if "task_index" in df else 0
        instruction = self.prompt or task_by_index.get(task_index) or self.task_family.replace("_", " ")
        image_streams = self._video_streams(root=root, episode_index=episode_index, timestamps=timestamps, steps=len(df), fps=fps)
        action_dim = int(actions.shape[-1])
        fields = [f"a{i}" for i in range(action_dim)]
        semantics = ActionSemantics(
            representation=self.action_representation,
            control_mode=self.control_mode,
            frame="robot_base",
            fields=fields,
            units=["unknown"] * action_dim,
            fps=fps,
            horizon=self.action_horizon,
            action_dim=action_dim,
            gripper_convention="dataset_native",
        )
        robot = _robot_card(self.robot_family, self.action_representation, fps)
        return Episode(
            episode_id=f"lerobot-{episode_index:06d}",
            dataset_id=self.dataset_id,
            source_type="human_demo",
            robot=robot,
            task=TaskCard(
                task_id=self.task_family,
                instruction=instruction,
                skill_tags=[self.task_family],
                scene_id=self.task_family,
                metadata={"task_index": task_index},
            ),
            scene=SceneCard(scene_id=self.task_family, metadata={"source": str(root)}),
            action_semantics=semantics,
            streams={
                **image_streams,
                "state": StreamData(
                    name="state",
                    stream_type=StreamType.PROPRIOCEPTION,
                    fps=fps,
                    shape=list(state.shape),
                    dtype="float32",
                    frame="robot_base",
                    timestamps=timestamps,
                    data=state,
                ),
                "action": StreamData(
                    name="action",
                    stream_type=StreamType.ACTION,
                    fps=fps,
                    shape=list(actions.shape),
                    dtype="float32",
                    frame="robot_base",
                    timestamps=timestamps,
                    data=actions,
                    metadata={
                        "role": "canonical_action",
                        "source_column": self._action_source_column(),
                        "label_source": self.label_source,
                        "use_next_state_as_action": self.use_next_state_as_action,
                        "use_delta_joint_actions": self.use_delta_joint_actions,
                        "representation": self.action_representation,
                        "control_mode": self.control_mode,
                    },
                ),
                "language": StreamData(
                    name="language",
                    stream_type=StreamType.LANGUAGE,
                    fps=0.0,
                    shape=[1],
                    dtype="str",
                    frame=None,
                    data=[instruction],
                ),
            },
            metadata={
                "source_path": str(parquet_path),
                "source_dataset_path": str(root),
                "adapter": "LeRobotAdapter",
                "real_dataset": True,
                "video_streams": sorted(image_streams),
                "label_source": self.label_source,
                "action_source_column": self._action_source_column(),
                "action_representation": self.action_representation,
                "control_mode": self.control_mode,
                "action_horizon": self.action_horizon,
            },
        )

    def _action_labels(self, df: pd.DataFrame, state: np.ndarray) -> np.ndarray:
        if self.use_next_state_as_action or self.label_source == "state_next":
            next_state = np.concatenate([state[1:], state[-1:]], axis=0)
            if self.use_delta_joint_actions:
                return (next_state - state).astype(np.float32)
            return next_state.astype(np.float32)
        if self.label_source in {"action", "actions"}:
            return np.stack(df["actions"].to_numpy()).astype(np.float32)
        if self.label_source == "state":
            return state.astype(np.float32)
        raise ValueError(f"unsupported LeRobot action label source: {self.label_source}")

    def _action_source_column(self) -> str:
        if self.use_next_state_as_action or self.label_source == "state_next":
            return "state_next_delta" if self.use_delta_joint_actions else "state_next"
        if self.label_source in {"action", "actions"}:
            return "actions"
        return self.label_source

    def _video_streams(
        self,
        *,
        root: Path,
        episode_index: int,
        timestamps: list[float],
        steps: int,
        fps: float,
    ) -> dict[str, StreamData]:
        streams: dict[str, StreamData] = {}
        for model_name, video_key in self.image_map.items():
            stream_name = _model_image_stream_name(model_name)
            video_path = _find_video_path(root, video_key=video_key, episode_index=episode_index)
            frames = (
                _read_video_prefix(
                    video_path,
                    steps=steps,
                    image_height=self.image_height,
                    image_width=self.image_width,
                )
                if self.load_video_data
                else None
            )
            streams[stream_name] = StreamData(
                name=stream_name,
                stream_type=StreamType.RGB_VIDEO,
                fps=fps,
                shape=list(frames.shape) if frames is not None else [steps, self.image_height, self.image_width, 3],
                dtype="uint8",
                frame=video_key,
                timestamps=timestamps,
                data=frames,
                metadata={
                    "video_key": video_key,
                    "source_path": str(video_path),
                    "placeholder": False,
                    "lazy_video_data": frames is None,
                },
            )
        if not streams:
            raise ValueError("LeRobotAdapter requires image_map to decode real video streams")
        return streams


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_tasks(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    tasks: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        tasks[int(item["task_index"])] = str(item["task"])
    return tasks


def _episode_index(path: Path) -> int:
    return int(path.stem.replace("episode_", ""))


def _pad_or_trim(array: np.ndarray, dim: int) -> np.ndarray:
    if array.shape[-1] == dim:
        return array.astype(np.float32)
    if array.shape[-1] > dim:
        return array[..., :dim].astype(np.float32)
    pad = np.zeros((*array.shape[:-1], dim - array.shape[-1]), dtype=np.float32)
    return np.concatenate([array, pad], axis=-1).astype(np.float32)


def _model_image_stream_name(model_name: str) -> str:
    mapping = {
        "top_head": "front_rgb",
        "hand_left": "wrist_rgb",
        "hand_right": "right_wrist_rgb",
    }
    return mapping.get(model_name, f"{model_name}_rgb")


def _find_video_path(root: Path, *, video_key: str, episode_index: int) -> Path:
    pattern = f"videos/chunk-*/{video_key}/episode_{episode_index:06d}.mp4"
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"missing LeRobot video for {video_key=} {episode_index=}: {root / pattern}")
    return matches[0]


def _read_video_prefix(video_path: Path, *, steps: int, image_height: int, image_width: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        for _ in range(steps):
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(frame_rgb, (image_width, image_height), interpolation=cv2.INTER_AREA)
            frames.append(resized.astype(np.uint8))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"failed to decode any frames from video: {video_path}")
    while len(frames) < steps:
        frames.append(frames[-1].copy())
    return np.stack(frames, axis=0)


def read_video_window(video_path: str | Path, *, start: int, steps: int, image_height: int, image_width: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        for _ in range(steps):
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(frame_rgb, (image_width, image_height), interpolation=cv2.INTER_AREA)
            frames.append(resized.astype(np.uint8))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"failed to decode frames from video: {video_path}")
    while len(frames) < steps:
        frames.append(frames[-1].copy())
    return np.stack(frames, axis=0)


def _robot_card(robot_family: str, action_representation: str, fps: float) -> RobotCard:
    embodiment = EmbodimentType.DUAL_ARM if "dual" in robot_family or "aloha" in robot_family else EmbodimentType.SINGLE_ARM
    joint_count = 14 if embodiment == EmbodimentType.DUAL_ARM else 7
    joints = [f"joint_{index}" for index in range(joint_count)]
    return RobotCard(
        robot_id=robot_family or "lerobot_robot",
        embodiment_type=embodiment,
        joint_names=joints,
        joint_limits={name: (-3.14, 3.14) for name in joints},
        eef_names=["left_eef", "right_eef"] if embodiment == EmbodimentType.DUAL_ARM else ["eef"],
        sensors={"front_rgb": "camera", "proprioception": "joint_state"},
        controller={"type": action_representation, "rate_hz": fps},
        supported_action_representations=[
            action_representation,
            "eef_pose_quaternion",
            "eef_delta_pose_gripper",
            "eef_absolute_pose_gripper",
            "joint_position",
            "joint_delta",
        ],
        control_frequency=fps,
        metadata={"family": robot_family, "source": "lerobot_adapter"},
    )


ADAPTER_REGISTRY.register("lerobot", LeRobotAdapter)
