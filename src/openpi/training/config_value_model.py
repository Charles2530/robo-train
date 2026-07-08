"""Distributional value model training configs."""

from __future__ import annotations

import openpi.models.pi0_config as pi0_config
import openpi.transforms as _transforms


_REPACK_COMMON = {
    "images": {
        "top_head": "observation.images.top_head",
        "hand_left": "observation.images.hand_left",
        "hand_right": "observation.images.hand_right",
    },
    "state": "observation.state",
    "actions": "action",
    "episode_length": "episode_length",
    "frame_index": "frame_index",
    "episode_index": "episode_index",
}


def get_value_model_configs():
    from openpi.training.config import KAI0_ROOT
    from openpi.training.config import TASK_A_ROOT
    from openpi.training.config import DataConfig
    from openpi.training.config import LerobotAgilexDataConfig
    from openpi.training.config import TrainConfig

    def _make_value_config(
        name: str,
        *,
        v_max: float,
        progress_key: str,
        repo_id: str,
        repo_ids: list[str] | None,
        exclude_tasks: list[str] | None,
        prompt_from_task: bool,
    ) -> TrainConfig:
        return TrainConfig(
            name=name,
            value_estimator=True,
            advantage_estimator=True,
            model=pi0_config.AdvantageEstimatorC51Config(
                pi05=True,
                loss_value_weight=1.,
                loss_action_weight=0.,
                discrete_state_input=False,
                num_atoms=51,
                v_min=0.0,
                v_max=v_max,
                freeze_vision=True,
            ),
            data=LerobotAgilexDataConfig(
                repo_id=repo_id,
                repo_ids=repo_ids,
                exclude_tasks=exclude_tasks,
                base_config=DataConfig(prompt_from_task=True) if prompt_from_task else None,
                default_prompt="Flatten and fold the cloth.",
                repack_transforms=_transforms.Group(
                    inputs=[_transforms.RepackTransform({**_REPACK_COMMON, "progress": progress_key})]
                ),
            ),
            pytorch_weight_path=f"{KAI0_ROOT}/checkpoints/pi05_base_pytorch",
            num_train_steps=100_000,
            keep_period=10000,
            save_interval=10000,
            num_workers=36,
            batch_size=256,
            skip_norm_stats=True,
        )

    R = KAI0_ROOT
    # advantage_dagger_merge0424_mirror
    MULTI_REPO_IDS = [
        f"{TASK_A_ROOT}/advantage",
        f"{TASK_A_ROOT}/dagger",
        f"{R}/data/realworldmerge/merge0424",
        f"{R}/data/realworldmerge/merge0424mirror",
    ]
    EXCLUDE = ["Task: fold the cloth. Scene: internal. Type: rollout."]

    return [
        # #1: 进度条件归一化进度 [0,1]，单数据集
        _make_value_config(
            "distributional_value_model_stage_progress_gt",
            v_max=1.0,
            progress_key="stage_progress_gt",
            repo_id=f"{TASK_A_ROOT}/advantage",
            repo_ids=None,
            exclude_tasks=None,
            prompt_from_task=False,
        ),
        # #2: 剩余距离（所有关节），多数据集
        _make_value_config(
            "distributional_value_model_remaindisall",
            v_max=50.0,
            progress_key="remaindisall",
            repo_id=f"{TASK_A_ROOT}/advantage",
            repo_ids=MULTI_REPO_IDS,
            exclude_tasks=EXCLUDE,
            prompt_from_task=False,
        ),
        # #3: 剩余帧数，多数据集
        _make_value_config(
            "distributional_value_model_remaining_frames",
            v_max=2000.0,
            progress_key="remaining_frames",
            repo_id=f"{TASK_A_ROOT}/advantage",
            repo_ids=MULTI_REPO_IDS,
            exclude_tasks=EXCLUDE,
            prompt_from_task=False,
        ),
        # #4: 剩余距离 + prompt 条件化，多数据集
        _make_value_config(
            "distributional_value_model_remaindisall_prompt_cond",
            v_max=50.0,
            progress_key="remaindisall",
            repo_id=f"{TASK_A_ROOT}/advantage",
            repo_ids=MULTI_REPO_IDS,
            exclude_tasks=EXCLUDE,
            prompt_from_task=True,  # prompt 条件化
        ),
    ]
