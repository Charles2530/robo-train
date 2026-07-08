"""FlattenFold AWBC and Prompt Conditioning training configs."""

import openpi.models.pi0_config as pi0_config
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.weight_loaders as weight_loaders


def get_action_model_configs():
    # Import here to avoid circular imports.
    from openpi.training.config import KAI0_ROOT
    from openpi.training.config import TASK_A_ROOT
    from openpi.training.config import DataConfig
    from openpi.training.config import LerobotAgilexDataConfig
    from openpi.training.config import LerobotARXDataConfig
    from openpi.training.config import TrainConfig
    import openpi.transforms as _transforms

    return [

        TrainConfig(
            name="pi05_flatten_fold_normal_test",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
                repo_id=f"{KAI0_ROOT}/data/realworldmerge/merge0424",
                default_prompt="Flatten and fold the cloth.",
                use_delta_joint_actions=False,
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),
        #**************************FlattenFold AWBC*******************************
        # prompt_from_task=True 会从数据集里读取每条样本的 task 字段作为 prompt，default_prompt 只在数据里没有 task 字段时才作为兜底。
        # {"task_index": 0, "task": "fold the cloth, Advantage: negative"}
        # {"task_index": 1, "task": "fold the cloth, Advantage: positive"}


        TrainConfig(
            name="pi05_flatten_fold_awbc",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
                repo_id=f"{TASK_A_ROOT}/advantage",
                default_prompt="Flatten and fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),
        TrainConfig(
            name="pi05_flatten_fold_awbc_freeze_siglip",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
            # advantage
                repo_id=f"{TASK_A_ROOT}/advantage",
            # advantage700_0408to0415
                # repo_id=f"{TASK_A_ROOT}/advantage_700",
                # repo_ids=[f"{TASK_A_ROOT}/advantage_700", f"{KAI0_ROOT}/data/0408to0415"],
            # advantage_0408to0415
                # repo_id=f"{TASK_A_ROOT}/advantage",
                # repo_ids=[f"{TASK_A_ROOT}/advantage", f"{KAI0_ROOT}/data/0408to0415"],
            # advantage_dagger
                # repo_id=f"{TASK_A_ROOT}/advantage",
                # repo_ids=[f"{TASK_A_ROOT}/advantage", f"{TASK_A_ROOT}/dagger"],
            # advantage700_0408to0415filter_mirror
                # repo_id=f"{TASK_A_ROOT}/advantage_700",
                # repo_ids=[f"{TASK_A_ROOT}/advantage_700", f"{KAI0_ROOT}/data/0408to0415filter", f"{KAI0_ROOT}/data/0408to0415filtermirror"],
                default_prompt="Flatten and fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),


        TrainConfig(
            name="pi05_flatten_fold_normal",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
            # base
                repo_id=f"{TASK_A_ROOT}/base",
            # 0408to0413
                # repo_id=f"{KAI0_ROOT}/data/0408to0413",
                default_prompt="fold the cloth, Advantage: positive",
                use_delta_joint_actions=False,
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),

        TrainConfig(
            name="pi05_flatten_fold_normal_freeze_siglip",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
            # 0408to0413
                repo_id=f"{KAI0_ROOT}/data/0408to0413",
            # 0408to0415
                # repo_id=f"{KAI0_ROOT}/data/0408to0415",
                default_prompt="fold the cloth, Advantage: positive",
                use_delta_joint_actions=False,
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),


        TrainConfig(
            name="kai05_flatten_fold_normal_freeze_vlm",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
            # 0408to0413
                repo_id=f"{KAI0_ROOT}/data/0408to0413",
            # 0408to0415
                # repo_id=f"{KAI0_ROOT}/data/0408to0415",
                default_prompt="fold the cloth, Advantage: positive",
                use_delta_joint_actions=False,
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_flatten_fold_awbc_freeze_siglip/advantage/50000/params"),
            freeze_filter=nnx_utils.PathRegex(".*PaliGemma.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),

        TrainConfig(
            name="kai05_flatten_fold_normal_freeze_siglip",
            model=pi0_config.Pi0Config(pi05=True),
            data = LerobotAgilexDataConfig(
            # 0408to0413
                repo_id=f"{KAI0_ROOT}/data/0408to0413",
            # 0408to0415
                # repo_id=f"{KAI0_ROOT}/data/0408to0415",
                default_prompt="fold the cloth, Advantage: positive",
                use_delta_joint_actions=False,
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_flatten_fold_awbc_freeze_siglip/advantage/50000/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),
        #**************************FlattenFold AWBC (PyTorch)*******************************
        TrainConfig(
            name="pi05_flatten_fold_awbc_torch",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotAgilexDataConfig(
                repo_id=f"{TASK_A_ROOT}/advantage",
                default_prompt="Flatten and fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
            ),
            pytorch_weight_path=f"{KAI0_ROOT}/checkpoints/pi05_base_pytorch",
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),

        TrainConfig(
            name="pi05_flatten_fold_awbc_torch_freeze_siglip",
            model=pi0_config.Pi0Config(pi05=True, freeze_vision=True),
            data=LerobotAgilexDataConfig(
                repo_id=f"{TASK_A_ROOT}/advantage",
                default_prompt="Flatten and fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
            ),
            pytorch_weight_path=f"{KAI0_ROOT}/checkpoints/pi05_base_pytorch",
        # bf16(默认)(默认新版autocast)
            # pytorch_training_precision="bfloat16",  
        # fp32
            # pytorch_training_precision="float32",
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),



        #**************************Prompt Conditioning (π0.7-style)*******************************
        # Baseline: 三数据集联合训练，统一 default_prompt，无 prompt_dropout —— 作为 π0.7 风格条件化的对照组

        TrainConfig(
            name="pi05_flatten_fold_prompt_cond_baseline",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotAgilexDataConfig(
            # advantage_dagger_merge0422
                repo_id=f"{KAI0_ROOT}/data/realworld/merge0422",
                repo_ids=[
                    f"{KAI0_ROOT}/data/realworld/merge0422",
                    f"{TASK_A_ROOT}/advantage",
                    f"{TASK_A_ROOT}/dagger",
                ],
                default_prompt="Task: fold the cloth.",
                use_delta_joint_actions=False,
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),


        TrainConfig(
            name="pi05_flatten_fold_prompt_cond",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotAgilexDataConfig(
            # advantage_dagger_merge0422
                # repo_id=f"{KAI0_ROOT}/data/realworld/merge0422",
                # repo_ids=[
                #     f"{KAI0_ROOT}/data/realworld/merge0422",
                #     f"{TASK_A_ROOT}/advantage",
                #     f"{TASK_A_ROOT}/dagger",
                # ],
            # advantage_dagger_merge0424_mirror
                repo_id=f"{KAI0_ROOT}/data/realworldmerge/merge0424",
                repo_ids=[
                    f"{KAI0_ROOT}/data/realworldmerge/merge0424",
                    f"{KAI0_ROOT}/data/realworldmerge/merge0424mirror",
                    f"{TASK_A_ROOT}/advantage",
                    f"{TASK_A_ROOT}/dagger",
                ],
                default_prompt="Task: fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
                # speed_thresholds=(0.982442, 1.560820),  # data/realworld/merge0422 data/Task_A/advantage data/Task_A/dagger
                speed_thresholds=(0.928338, 1.483727),  # data/realworldmerge/merge0424 data/realworldmerge/merge0424mirror data/Task_A/advantage data/Task_A/dagger
                prompt_dropout={
                    "p_unconditional": 0.10,
                    "p_metadata_block": 0.15,
                    "p_scene": 0.05,
                    "p_type": 0.05,
                    "p_quality": 0.10,
                    "p_speed": 0.10,
                },
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),

        # Variant: merge0422 (internal) sampling weight x2.
        # Achieved by duplicating the repo_id; MultiLeRobotDataset will concatenate it twice,
        # and _aggregate_norm_stats counts it twice in the equal-weight 1:1:1 aggregation (→ effectively 2:1:1).
        TrainConfig(
            name="pi05_flatten_fold_prompt_cond_internal2x",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotAgilexDataConfig(
                repo_id=f"{KAI0_ROOT}/data/realworld/merge0422",
                repo_ids=[
                    f"{KAI0_ROOT}/data/realworld/merge0422",
                    f"{KAI0_ROOT}/data/realworld/merge0422",  # duplicate → x2
                    f"{TASK_A_ROOT}/advantage",
                    f"{TASK_A_ROOT}/dagger",
                ],
                default_prompt="Task: fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
                speed_thresholds=(0.982442, 1.560820), # data/realworld/merge0422 data/Task_A/advantage data/Task_A/dagger
                prompt_dropout={
                    "p_unconditional": 0.10,
                    "p_metadata_block": 0.15,
                    "p_scene": 0.05,
                    "p_type": 0.05,
                    "p_quality": 0.10,
                    "p_speed": 0.10,
                },
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),

        #**************************FlattenFold Prompt Cond RTC Inference*******************************
        # RTC is test-time only. Use the SAME checkpoint as pi05_flatten_fold_prompt_cond.
        #**************************Arrange Flowers (RoboChallenge Table30)*******************************
        # Dataset: processed/RoboChallenge_Table30_v2.1_pyav_g2/arrange_flowers (LeRobot v2.1)
        # Robot: ARX5 single-arm, 3 cameras: global_image / wrist_image / right_image
        # State: 7-dim EEF pose [x,y,z,roll,pitch,yaw,grip]  (RC action_type="leftpos")
        # Action: 7-dim EEF pose [x,y,z,roll,pitch,yaw,grip] (RC action_type="leftpos")
        TrainConfig(
            name="pi05_arrange_flowers",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30_v2.1_pyav_g2/arrange_flowers",
                # repo_id=f"/arrange_flowers_v2.1",
                default_prompt="insert the three flowers on the table into the vase one by one",
                use_delta_joint_actions=False,
                output_dim=7,
                action_sequence_keys=("actions",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "wrist_image",
                                    "hand_right": "right_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        # Same as pi05_arrange_flowers but videos re-encoded with GOP=2 for fast random decode.
        # See arrange_flowers_v2.1_pyav_g2/analysis.md
        TrainConfig(
            name="pi05_arrange_flowers_sparse",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30_v2.1_pyav_g2/arrange_flowers",
                # repo_id=f"/arrange_flowers_v2.1_pyav_g2",
                default_prompt="insert the three flowers on the table into the vase one by one",
                use_delta_joint_actions=False,
                output_dim=7,
                action_sequence_keys=("actions",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "wrist_image",
                                    "hand_right": "right_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        TrainConfig(
            name="pi05_arrange_flowers_prompt_from_task",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/data/temp/arrange_flowers_v2.1",
                default_prompt="insert the three flowers on the table into the vase one by one",
                use_delta_joint_actions=False,
                output_dim=7,
                action_sequence_keys=("actions",),
                base_config=DataConfig(prompt_from_task=True),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "wrist_image",
                                    "hand_right": "right_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        #**************************Arrange Flowers (RoboChallenge Table30v2)*******************************
        # Dataset: processed/RoboChallenge_Table30v2_v2.1_pyav_g2/arrange_flowers (LeRobot v2.1, pyav GOP=2)
        # Robot: ARX5 single-arm, 3 cameras: global_image / wrist_image / side_image
        # State: 7-dim joint angles [j0..j5, gripper]                 (RC action_type="leftjoint")
        # Action: 8-dim EEF pose [x,y,z,qx,qy,qz,qw,grip] quaternion (RC action_type="leftpos")
        # WARNING: cross-space (joint state + pose action). Use pi05_arrange_flowers_table30v2_joint instead.
        # Task: "Put the 4 flowers into the vase."
        TrainConfig(
            name="pi05_arrange_flowers_table30v2",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30v2_v2.1_pyav_g2/arrange_flowers",
                default_prompt="Put the 4 flowers into the vase.",
                use_delta_joint_actions=False,
                output_dim=8,
                action_sequence_keys=("actions",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "wrist_image",
                                    "hand_right": "side_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        #**************************Arrange Flowers Table30v2 — joint→joint (RECOMMENDED)***********************
        # Dataset: processed/RoboChallenge_Table30v2_v2.1_pyav_g2/arrange_flowers
        # Robot: ARX5 single-arm, state=7-dim joint, action label=state(t+1..t+H) joint
        # This matches the same-space paradigm as xiaoyu_Task_A/advantage.
        # Norm-stats for `actions` are auto-derived from the `state` stats at training start.
        TrainConfig(
            name="pi05_arrange_flowers_table30v2_joint",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30v2_v2.1_pyav_g2/arrange_flowers",
                default_prompt="Put the 4 flowers into the vase.",
                use_delta_joint_actions=False,
                use_next_state_as_action=True,
                output_dim=7,   # joint state dim (6 joints + 1 gripper)
                action_sequence_keys=("actions",),  # unused when use_next_state_as_action=True
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "wrist_image",
                                    "hand_right": "side_image",
                                },
                                "state": "state",
                                "actions": "actions",  # replaced by state(t+1..t+H) in data_loader
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        #**************************Put the Books Back (RoboChallenge Table30v2)*******************************
        # Dataset: processed/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back (LeRobot v2.1, pyav GOP=2)
        # Robot: ALOHA dual-arm, 3 cameras: global_image / left_wrist_image / right_wrist_image
        # State: 14-dim joint angles [Lj0..j5,Lgrip, Rj0..j5,Rgrip]  (RC action_type="joint")
        # Action: 16-dim EEF pose [Lx,y,z,qx,qy,qz,qw,grip, Rx,y,z,qx,qy,qz,qw,grip] (RC action_type="pos")
        # WARNING: cross-space (joint state + pose action). Use pi05_put_the_books_back_table30v2_joint instead.
        # Task: "Place the books back onto the bookshelf."
        TrainConfig(
            name="pi05_put_the_books_back_table30v2",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back",
                default_prompt="Place the books back onto the bookshelf.",
                use_delta_joint_actions=False,
                output_dim=16,
                action_sequence_keys=("actions",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "left_wrist_image",
                                    "hand_right": "right_wrist_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        #**************************Put the Books Back Table30v2 — joint→joint (RECOMMENDED)*********************
        # Dataset: processed/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back
        # Robot: ALOHA dual-arm, state=14-dim joint, action label=state(t+1..t+H) joint
        # Same-space training: aligns with the advantage dataset paradigm.
        TrainConfig(
            name="pi05_put_the_books_back_table30v2_joint",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back",
                default_prompt="Place the books back onto the bookshelf.",
                use_delta_joint_actions=False,
                use_next_state_as_action=True,
                output_dim=14,  # joint state dim (left 6j+grip + right 6j+grip)
                action_sequence_keys=("actions",),  # unused when use_next_state_as_action=True
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "left_wrist_image",
                                    "hand_right": "right_wrist_image",
                                },
                                "state": "state",
                                "actions": "actions",  # replaced by state(t+1..t+H) in data_loader
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        TrainConfig(
            name="pi05_put_the_books_back_table30v2_joint_freeze_siglip",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back",
                default_prompt="Place the books back onto the bookshelf.",
                use_delta_joint_actions=False,
                use_next_state_as_action=True,
                output_dim=14,
                action_sequence_keys=("actions",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "left_wrist_image",
                                    "hand_right": "right_wrist_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        #**************************Put the Books Back Table30v2 — joint delta (state(t+k)-state(t))*****
        # Same as joint config but labels are delta joint angles w.r.t. state(t); grippers stay absolute.
        # Norm-stats: norm_stats_joint_delta.json (auto-generated on first train run).
        TrainConfig(
            name="pi05_put_the_books_back_table30v2_joint_delta",
            model=pi0_config.Pi0Config(pi05=True),
            data=LerobotARXDataConfig(
                repo_id=f"{KAI0_ROOT}/processed/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back",
                default_prompt="Place the books back onto the bookshelf.",
                use_delta_joint_actions=True,
                use_next_state_as_action=True,
                output_dim=14,
                action_sequence_keys=("actions",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "images": {
                                    "top_head": "global_image",
                                    "hand_left": "left_wrist_image",
                                    "hand_right": "right_wrist_image",
                                },
                                "state": "state",
                                "actions": "actions",
                            }
                        )
                    ]
                ),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            num_train_steps=50_000,
            keep_period=5_000,
            num_workers=8,
            batch_size=256,
        ),

        TrainConfig(
            name="pi05_flatten_fold_prompt_cond_rtc",
            model=pi0_config.Pi0RTCConfig(pi05=True),
            data=LerobotAgilexDataConfig(
                repo_id=f"{KAI0_ROOT}/data/realworldmerge/merge0424",
                repo_ids=[
                    f"{KAI0_ROOT}/data/realworldmerge/merge0424",
                    f"{KAI0_ROOT}/data/realworldmerge/merge0424mirror",
                    f"{TASK_A_ROOT}/advantage",
                    f"{TASK_A_ROOT}/dagger",
                ],
                default_prompt="Task: fold the cloth.",
                use_delta_joint_actions=False,
                base_config=DataConfig(prompt_from_task=True),
                speed_thresholds=(0.928338, 1.483727),
                prompt_dropout={
                    "p_unconditional": 0.10,
                    "p_metadata_block": 0.15,
                    "p_scene": 0.05,
                    "p_type": 0.05,
                    "p_quality": 0.10,
                    "p_speed": 0.10,
                },
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{KAI0_ROOT}/checkpoints/pi05_base/params"),
            freeze_filter=nnx_utils.PathRegex(".*img.*"),
            num_train_steps=70_000,
            keep_period=5000,
            num_workers=8,
            batch_size=256,
        ),

    ]
