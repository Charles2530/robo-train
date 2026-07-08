import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from robo_train.data.adapters.lerobot_adapter import LeRobotAdapter
from frameworks.kai0.framework_adapter import Kai0FrameworkPlugin
from frameworks.kai0.in_process_training import build_in_process_training_plan
from frameworks.kai0.profile_to_experiment_config import build_experiment_config
from frameworks.kai0.train_profile_loader import load_train_profile
from frameworks.kai0.train_profile_schema import Kai0CheckpointConfig, Kai0TrainProfile
from robo_train.training.torch_behavior_cloning_trainer import TorchBehaviorCloningTrainer
from robo_train.training.training_checkpoint_artifacts import TrainingArtifact


def test_kai0_layered_profile_preserves_dataset_and_checkpoint_paths():
    profile = load_train_profile("pi05_put_the_books_back_table30v2_joint_delta")

    assert profile.config_name == "pi05_put_the_books_back_table30v2_joint_delta"
    assert profile.data.dataset_id == "robochallenge_table30v2_aloha_dual_arm"
    assert profile.data.dataset_type == "RoboChallenge_Table30v2"
    assert profile.data.dataset_path == "datasets/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back"
    assert profile.data.supported_frameworks == ["kai0"]
    assert profile.checkpoint.params_path == "checkpoints/kai0/kai0-base/pi05_base/params"
    assert profile.data.image_map == {
        "top_head": "global_image",
        "hand_left": "left_wrist_image",
        "hand_right": "right_wrist_image",
    }
    assert profile.action.action_dim == 14
    assert profile.action.representation == "joint_delta"
    assert profile.action.use_next_state_as_action is True
    assert profile.action.use_delta_joint_actions is True
    assert profile.model.policy_type == "torch_pi05_flow"
    assert profile.model.latent_dim == 144
    assert profile.model.prefix_hidden_dim == 2048
    assert profile.model.action_horizon == 50
    assert profile.model.max_action_dim == 32
    assert profile.model.max_state_dim == 32
    assert profile.model.max_token_len == 200
    assert profile.train.batch_size == 256
    assert profile.train.num_train_steps == 50_000


def test_kai0_profile_single_card_batch_size_is_set_for_table30v2_tasks():
    table30v2_profiles = [
        "pi05_put_the_books_back_table30v2",
        "pi05_put_the_books_back_table30v2_joint",
        "pi05_put_the_books_back_table30v2_joint_delta",
        "pi05_arrange_flowers_table30v2",
    ]
    for name in table30v2_profiles:
        profile = load_train_profile(name)
        assert profile.train.single_card_batch_size == 8, f"{name}: expected single_card_batch_size=8"

    for name in ["pi05_arrange_flowers", "pi05_arrange_flowers_sparse"]:
        profile = load_train_profile(name)
        assert profile.train.single_card_batch_size is None, f"{name}: expected single_card_batch_size=None"


def test_kai0_profile_encode_variant_from_metadata():
    profile = load_train_profile("pi05_arrange_flowers_encode")
    assert profile.profile.default_encode_variant == "ffmpeg_gop30"


def test_kai0_task_profiles_do_not_inherit_from_other_task_profiles():
    tasks_dir = Path("configs/frameworks/kai0/tasks")
    for path in tasks_dir.glob("*.yaml"):
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for default in payload.get("defaults", []) or []:
            if isinstance(default, dict):
                default = next(iter(default.values()))
            assert "/" in default, f"{path} must not inherit from another task profile: {default}"


def test_kai0_profile_builds_experiment_config_with_overrides():
    profile = load_train_profile("pi05_arrange_flowers_table30v2")
    experiment = build_experiment_config(
        profile,
        exp_name="smoke-table30v2",
        batch_size=8,
        num_train_steps=12,
        num_workers=2,
    )

    assert experiment.experiment_id == "smoke-table30v2"
    assert experiment.datasets[0].manifest.source_uri == profile.data.dataset_path
    assert experiment.datasets[0].manifest.dataset_id == "robochallenge_table30v2_arx5_single_arm"
    assert experiment.datasets[0].manifest.metadata["dataset_type"] == "RoboChallenge_Table30v2"
    assert experiment.policy.action_dim == 8
    assert experiment.trainer.batch_size == 8
    assert experiment.trainer.kwargs["num_train_steps"] == 12
    assert experiment.trainer.kwargs["num_workers"] == 2
    assert experiment.policy.kwargs["discrete_state_input"] is True
    assert experiment.policy.kwargs["max_token_len"] == 200
    assert experiment.policy.kwargs["prompt_vocab_size"] == 257_152
    assert experiment.policy.kwargs["prompt_restored_vocab_size"] == 512
    assert experiment.policy.kwargs["prompt_fallback_bucket_count"] == 8192
    assert experiment.policy.kwargs["freeze_prompt_embedding"] is False
    assert experiment.policy.kwargs["prompt_tokenizer_backend"] == "byte_state_fallback"
    assert experiment.policy.kwargs["prefix_hidden_dim"] == 2048
    assert experiment.policy.kwargs["restore_prefix_llm_parameters"] is False
    assert experiment.policy.kwargs["restore_suffix_llm_parameters"] is False
    assert experiment.policy.kwargs["execute_prefix_llm_tokens"] is False
    assert experiment.policy.kwargs["execute_prefix_llm_context"] is False
    assert experiment.policy.kwargs["execute_suffix_llm_parameters"] is False
    assert experiment.policy.kwargs["vision_encoder_backend"] == "orbax_paligemma_vision_bridge"
    assert experiment.policy.kwargs["language_encoder_backend"] == "local_gemma_like"


def test_kai0_profile_rejects_unsupported_dataset_framework_combo():
    profile = load_train_profile("pi05_put_the_books_back_table30v2").model_dump(mode="python")
    profile["data"]["dataset_id"] = "libero"
    profile["data"]["dataset_type"] = "LIBERO"
    profile["data"]["dataset_path"] = "datasets/LIBERO"
    profile["data"]["supported_frameworks"] = ["dreamzero"]

    with pytest.raises(ValidationError, match="does not support framework 'kai0'"):
        Kai0TrainProfile.model_validate(profile)


def test_kai0_train_cli_dry_run_is_in_process_payload():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "robo_train.cli.train",
            "--framework",
            "kai0",
            "pi05_arrange_flowers",
            "--dry-run",
            "--json",
            "--exp_name",
            "dry-run-arrange",
            "--num_train_steps",
            "3",
            "--backend-option",
            "data_source=real",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": f"{Path.cwd() / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"},
    )
    payload = json.loads(result.stdout)

    assert payload["profile"]["config_name"] == "pi05_arrange_flowers"
    assert payload["experiment"]["experiment_id"] == "dry-run-arrange"
    assert payload["experiment"]["trainer"]["kwargs"]["num_train_steps"] == 3
    assert payload["training"]["mode"] == "in_process"
    assert payload["training"]["runner"] == "TorchBehaviorCloningTrainer"
    assert payload["training"]["config_name"] == "pi05_arrange_flowers"
    assert payload["training"]["framework_family"] == "jax"
    assert payload["training"]["fsdp_devices"] == 1
    assert payload["training"]["wandb_enabled"] is False
    assert payload["training"]["wandb_mode"] == "disabled"
    assert payload["training"]["train_algorithm"] == "kai0_in_process_jax_compat"
    assert payload["training"]["image_height"] == 224
    assert payload["training"]["image_width"] == 224
    assert payload["training"]["image_resolution_source"] == "profile"
    assert payload["training"]["model_path"].endswith("checkpoints/kai0/runs/dry-run-arrange/model.pt")
    assert payload["training"]["artifact_path"].endswith("checkpoints/kai0/runs/dry-run-arrange/training_artifact.json")
    assert payload["training"]["metrics_path"].endswith("checkpoints/kai0/runs/dry-run-arrange/metrics.jsonl")
    assert payload["training"]["kai0_checkpoint_dir"].endswith("checkpoints/kai0/pi05_arrange_flowers/dry-run-arrange")
    assert payload["training"]["legacy_kai0_run_dir"].endswith(
        "checkpoints/kai0/runs/pi05_arrange_flowers/dry-run-arrange"
    )
    assert "backend" not in payload


def test_kai0_table30v2_script_defaults_to_real_data_source():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1"}
    default_result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
            "--num_train_steps",
            "1",
            "--batch_size",
            "2",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    default_payload = json.loads(default_result.stdout)

    explicit_result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
            "--num_train_steps",
            "1",
            "--batch_size",
            "2",
            "--backend-option",
            "data_source=synthetic",
            "--backend-option",
            "cache_prefix_context=false",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    explicit_payload = json.loads(explicit_result.stdout)

    assert default_payload["training"]["data_source"] == "real"
    assert default_payload["training"]["synthetic_fallback"] is False
    assert default_payload["training"]["max_episodes"] is None
    assert default_payload["training"]["max_steps"] is None
    assert default_payload["experiment"]["policy"]["kwargs"]["prompt_restored_vocab_size"] == 257_152
    assert default_payload["experiment"]["policy"]["kwargs"]["freeze_prompt_embedding"] is True
    assert default_payload["experiment"]["policy"]["kwargs"]["restore_prefix_llm_parameters"] is True
    assert default_payload["experiment"]["policy"]["kwargs"]["restore_suffix_llm_parameters"] is True
    assert default_payload["experiment"]["policy"]["kwargs"]["execute_prefix_llm_tokens"] is True
    assert default_payload["experiment"]["policy"]["kwargs"]["execute_suffix_llm_parameters"] is True
    assert default_payload["experiment"]["policy"]["kwargs"]["cache_prefix_context"] is True
    assert default_payload["experiment"]["policy"]["kwargs"]["eval_window_count"] == 16
    assert default_payload["experiment"]["policy"]["kwargs"]["prefix_cache_sample_count"] == 256
    assert explicit_payload["training"]["data_source"] == "synthetic"
    assert explicit_payload["training"]["synthetic_fallback"] is True
    assert explicit_payload["experiment"]["policy"]["kwargs"]["cache_prefix_context"] is False


def test_kai0_backend_option_enables_suffix_llm_parameter_restore():
    profile = load_train_profile("pi05_put_the_books_back_table30v2_joint")
    plugin = Kai0FrameworkPlugin()

    payload = plugin.build_launch_payload(
        profile,
        dry_run=True,
        num_train_steps=1,
        data_source="synthetic",
        restore_full_prompt_embedding="true",
        restore_prefix_llm_parameters="true",
        restore_suffix_llm_parameters="true",
        execute_prefix_llm_tokens="true",
        execute_prefix_llm_context="true",
        execute_suffix_llm_parameters="true",
        cache_prefix_context="true",
    )

    assert payload["experiment"]["policy"]["kwargs"]["prompt_restored_vocab_size"] == 257_152
    assert payload["experiment"]["policy"]["kwargs"]["freeze_prompt_embedding"] is True
    assert payload["experiment"]["policy"]["kwargs"]["restore_prefix_llm_parameters"] is True
    assert payload["experiment"]["policy"]["kwargs"]["restore_suffix_llm_parameters"] is True
    assert payload["experiment"]["policy"]["kwargs"]["execute_prefix_llm_tokens"] is True
    assert payload["experiment"]["policy"]["kwargs"]["execute_prefix_llm_context"] is True
    assert payload["experiment"]["policy"]["kwargs"]["execute_suffix_llm_parameters"] is True
    assert payload["experiment"]["policy"]["kwargs"]["cache_prefix_context"] is True


def test_kai0_plugin_builds_in_process_training_plan(tmp_path):
    profile = load_train_profile("pi05_arrange_flowers")
    plugin = Kai0FrameworkPlugin()

    payload = plugin.build_launch_payload(
        profile,
        dry_run=True,
        exp_name="dry-run-plan",
        num_train_steps=2,
        output_root=tmp_path,
        synthetic_episodes="2",
    )

    assert payload["training"] == build_in_process_training_plan(
        profile,
        exp_name="dry-run-plan",
        num_train_steps=2,
        output_root=tmp_path,
        synthetic_episodes="2",
    )
    assert payload["checks"]["depends_on_backend_source"] is False
    assert "command" not in payload["launcher"]


def test_kai0_plugin_run_training_writes_artifact(tmp_path):
    profile = load_train_profile("pi05_arrange_flowers_table30v2")
    plugin = Kai0FrameworkPlugin()

    exit_code = plugin.run_training(
        profile,
        exp_name="smoke-in-process",
        batch_size=1,
        num_train_steps=1,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="2",
    )

    artifact_path = tmp_path / "checkpoints/kai0/runs/smoke-in-process/training_artifact.json"
    log_path = tmp_path / "logs/kai0/smoke-in-process.log"
    artifact = TrainingArtifact.from_json(artifact_path)

    assert exit_code == 0
    assert log_path.is_file()
    assert (tmp_path / "checkpoints/kai0/runs/smoke-in-process/metrics.jsonl").is_file()
    assert (tmp_path / "checkpoints/kai0/runs/smoke-in-process/model.pt").is_file()
    assert (tmp_path / "checkpoints/kai0/pi05_arrange_flowers_table30v2/smoke-in-process/model.pt").is_file()
    assert (
        tmp_path / "checkpoints/kai0/runs/pi05_arrange_flowers_table30v2/smoke-in-process/model.pt"
    ).is_file()
    assert (
        tmp_path / "checkpoints/kai0/runs/pi05_arrange_flowers_table30v2/smoke-in-process/training_artifact.json"
    ).is_file()
    assert (
        tmp_path / "checkpoints/kai0/runs/pi05_arrange_flowers_table30v2/smoke-in-process/wandb_id.txt"
    ).read_text(encoding="utf-8") == "smoke-in-process"
    assert artifact.checkpoint.experiment_id == "smoke-in-process"
    assert artifact.checkpoint.step == 1
    assert artifact.checkpoint.metadata["runner"] == "TorchBehaviorCloningTrainer"
    assert artifact.checkpoint.metadata["framework_family"] == "jax"
    assert artifact.checkpoint.metadata["train_algorithm"] == "kai0_in_process_jax_compat"
    assert artifact.checkpoint.metadata["fsdp_devices"] == 1
    assert artifact.checkpoint.metadata["wandb_enabled"] is True
    assert artifact.checkpoint.metadata["wandb_mode"] == "enabled"
    assert artifact.checkpoint.metadata["checkpoint_path"] == profile.checkpoint.params_path
    assert artifact.checkpoint.metadata["device"] in {"cpu", "cuda"}
    assert isinstance(artifact.checkpoint.metadata["torch_cuda_available"], bool)
    assert artifact.checkpoint.metadata["torch_cuda_device_count"] >= 0
    assert artifact.checkpoint.metadata["selected_device_type"] in {"cpu", "cuda"}
    assert isinstance(artifact.checkpoint.metadata["data_parallel_enabled"], bool)
    assert artifact.checkpoint.metadata["data_parallel_device_count"] >= 1
    assert artifact.checkpoint.metadata["legacy_kai0_run_dir"] == str(
        tmp_path / "checkpoints/kai0/runs/pi05_arrange_flowers_table30v2/smoke-in-process"
    )
    assert artifact.checkpoint.metadata["pretrained_checkpoint_status"] in {
        "missing",
        "missing_orbax_dependency",
        "loaded_orbax_projection",
        "loaded_orbax_projection_and_vision",
        "loaded_orbax_projection_and_prompt",
        "loaded_orbax_projection_vision_and_prompt",
    }
    assert isinstance(artifact.checkpoint.metadata["pretrained_checkpoint_loaded"], bool)
    if artifact.checkpoint.metadata["pretrained_checkpoint_status"] in {
        "loaded_orbax_projection",
        "loaded_orbax_projection_and_vision",
        "loaded_orbax_projection_and_prompt",
        "loaded_orbax_projection_vision_and_prompt",
    }:
        assert artifact.checkpoint.metadata["pretrained_checkpoint_loaded"] is True
        assert artifact.checkpoint.metrics["pretrained_loaded_key_count"] >= 8.0
    assert artifact.checkpoint.metrics["steps_completed"] == 1
    assert artifact.checkpoint.metrics["uses_cuda_device"] in {0.0, 1.0}
    assert artifact.checkpoint.metrics["torch_cuda_device_count"] >= 0.0
    assert artifact.checkpoint.metrics["data_parallel_enabled"] in {0.0, 1.0}
    assert artifact.checkpoint.metrics["data_parallel_device_count"] >= 1.0
    assert artifact.checkpoint.metrics["pretrained_checkpoint_requested"] == 1.0
    assert artifact.checkpoint.metrics["pretrained_checkpoint_loaded"] in {0.0, 1.0}
    assert "loss_delta" in artifact.checkpoint.metrics
    assert artifact.adapter_stats["episodes"] == 2
    assert artifact.adapter_stats["action_horizon"] == profile.model.action_horizon


def test_kai0_plugin_training_updates_torch_policy(tmp_path):
    profile = load_train_profile("pi05_arrange_flowers_table30v2")
    plugin = Kai0FrameworkPlugin()
    mismatch_candidate = (
        tmp_path
        / "checkpoints/kai0/runs"
        / profile.config_name
        / "old-run"
        / "123"
        / "params"
    )
    mismatch_candidate.mkdir(parents=True)
    (mismatch_candidate.parent / "_CHECKPOINT_METADATA").write_text("{}", encoding="utf-8")
    (mismatch_candidate / "_METADATA").write_text(
        json.dumps(
            {
                "tree_metadata": {
                    "('params', 'action_in_proj', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [4, 1024]}
                    },
                    "('params', 'action_in_proj', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [128]}
                    },
                    "('params', 'action_out_proj', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [128, 32]}
                    },
                    "('params', 'action_out_proj', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [4]}
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    matching_candidate = (
        tmp_path
        / "checkpoints/kai0/runs"
        / profile.config_name
        / "shape-compatible-run"
        / "100"
        / "params"
    )
    matching_candidate.mkdir(parents=True)
    (matching_candidate.parent / "_CHECKPOINT_METADATA").write_text("{}", encoding="utf-8")
    (matching_candidate.parent / "assets").mkdir()
    (matching_candidate.parent / "assets" / "norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    "state": {"mean": [0.0] * 32, "std": [1.0] * 32, "q01": [-1.0] * 32, "q99": [1.0] * 32},
                    "action": {"mean": [0.0] * 32, "std": [1.0] * 32, "q01": [-1.0] * 32, "q99": [1.0] * 32},
                }
            }
        ),
        encoding="utf-8",
    )
    (matching_candidate / "_METADATA").write_text(
        json.dumps(
            {
                "tree_metadata": {
                    "('params', 'action_in_proj', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [32, 1024]}
                    },
                    "('params', 'action_in_proj', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [1024]}
                    },
                    "('params', 'action_out_proj', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [1024, 32]}
                    },
                    "('params', 'action_out_proj', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [32]}
                    },
                    "('params', 'time_mlp_in', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [1024, 1024]}
                    },
                    "('params', 'time_mlp_in', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [1024]}
                    },
                    "('params', 'time_mlp_out', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [1024, 1024]}
                    },
                    "('params', 'time_mlp_out', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [1024]}
                    },
                    "('params', 'PaliGemma', 'img', 'embedding', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [14, 14, 3, 1152]}
                    },
                    "('params', 'PaliGemma', 'img', 'embedding', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [1152]}
                    },
                    "('params', 'PaliGemma', 'img', 'Transformer', 'encoder_norm', 'scale', 'value')": {
                        "value_metadata": {"write_shape": [1152]}
                    },
                    "('params', 'PaliGemma', 'img', 'Transformer', 'encoder_norm', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [1152]}
                    },
                    "('params', 'PaliGemma', 'img', 'head', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [1152, 2048]}
                    },
                    "('params', 'PaliGemma', 'img', 'head', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [2048]}
                    },
                    "('params', 'PaliGemma', 'img', 'pos_embedding', 'value')": {
                        "value_metadata": {"write_shape": [1, 256, 1152]}
                    },
                    "('params', 'PaliGemma', 'llm', 'embedder', 'input_embedding', 'value')": {
                        "value_metadata": {"write_shape": [257152, 2048]}
                    },
                    "('params', 'PaliGemma', 'llm', 'final_norm', 'scale', 'value')": {
                        "value_metadata": {"write_shape": [2048]}
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    exit_code = plugin.run_training(
        profile,
        exp_name="torch-bc-updates",
        batch_size=1,
        num_train_steps=5,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    )

    artifact_path = tmp_path / "checkpoints/kai0/runs/torch-bc-updates/training_artifact.json"
    model_path = tmp_path / "checkpoints/kai0/runs/torch-bc-updates/model.pt"
    artifact = TrainingArtifact.from_json(artifact_path)

    assert exit_code == 0
    assert model_path.is_file()
    saved_model = torch.load(model_path, map_location="cpu")
    assert saved_model["model_class"] == "Pi05FlowMatchingActionPolicy"
    assert saved_model["policy"]["latent_dim"] == 144
    state_keys = saved_model["model_state_dict"].keys()
    assert not any(key.startswith("module.") for key in state_keys)
    assert any(key.startswith("prefix_encoder.") for key in state_keys)
    assert any(key.startswith("prefix_encoder.image_encoder.patch_embedding.") for key in state_keys)
    assert any(key.startswith("prefix_encoder.image_encoder.prefix_projection.") for key in state_keys)
    assert any(key.startswith("prefix_encoder.prompt_encoder.token_embedding.") for key in state_keys)
    assert any(key.startswith("action_expert.") for key in state_keys)
    assert any(key.startswith("action_expert.action_in_proj.") for key in state_keys)
    assert any(key.startswith("action_expert.time_mlp_in.") for key in state_keys)
    assert any(key.startswith("action_expert.time_mlp_out.") for key in state_keys)
    assert any(key.startswith("action_expert.action_out_proj.") for key in state_keys)
    assert artifact.checkpoint.policy_type == "torch_pi05_flow"
    assert artifact.checkpoint.metadata["runner"] == "TorchBehaviorCloningTrainer"
    assert artifact.checkpoint.metadata["model_class"] == "Pi05FlowMatchingActionPolicy"
    assert artifact.checkpoint.metadata["vision_encoder_backend"] == "orbax_paligemma_vision_bridge"
    assert artifact.checkpoint.metadata["language_encoder_backend"] == "local_gemma_like"
    assert artifact.checkpoint.metadata["model_shape_summary"]["action_in_proj"]["weight"] == [1024, 32]
    assert artifact.checkpoint.metadata["model_shape_summary"]["time_mlp_in"]["weight"] == [1024, 1024]
    assert artifact.checkpoint.metadata["model_shape_summary"]["time_mlp_out"]["weight"] == [1024, 1024]
    assert artifact.checkpoint.metadata["model_shape_summary"]["action_out_proj"]["weight"] == [32, 1024]
    assert artifact.checkpoint.metadata["model_shape_summary"]["prefix_paligemma_patch_embedding"]["weight"] == [
        1152,
        3,
        14,
        14,
    ]
    assert artifact.checkpoint.metadata["model_shape_summary"]["prefix_paligemma_encoder_norm"]["weight"] == [1152]
    assert artifact.checkpoint.metadata["model_shape_summary"]["prefix_paligemma_encoder_norm"]["bias"] == [1152]
    assert artifact.checkpoint.metadata["model_shape_summary"]["prefix_paligemma_projection"]["weight"] == [2048, 1152]
    assert artifact.checkpoint.metadata["model_shape_summary"]["prefix_paligemma_pos_embedding"][""] == [1, 256, 1152]
    assert artifact.checkpoint.metadata["model_shape_summary"]["prefix_prompt_final_norm"]["weight"] == [2048]
    assert artifact.checkpoint.metadata["selected_orbax_projection_candidate"]["step"] == 100
    assert artifact.checkpoint.metadata["orbax_projection_shapes"]["action_in_proj"]["kernel"] == [32, 1024]
    assert artifact.checkpoint.metadata["orbax_projection_compatibility"]["compatible"] is True
    assert artifact.checkpoint.metadata["orbax_projection_compatibility"]["reason"] == "all_projection_shapes_match"
    assert artifact.checkpoint.metadata["orbax_projection_compatibility"]["modules"]["action_in_proj"] == {
        "compatible": True,
        "local_module": "action_in_proj",
        "local_kernel_shape_as_jax": [32, 1024],
        "orbax_kernel_shape": [32, 1024],
        "local_bias_shape": [1024],
        "orbax_bias_shape": [1024],
        "kernel_match": True,
        "bias_match": True,
    }
    assert artifact.checkpoint.metadata["reference_norm_stats_loaded"] is True
    assert artifact.checkpoint.metadata["reference_norm_stats_source"] == "compatible_orbax_candidate"
    assert artifact.checkpoint.metadata["reference_norm_stats_path"] == str(
        matching_candidate.parent / "assets" / "norm_stats.json"
    )
    assert artifact.checkpoint.metadata["norm_stats_summary"]["state"]["mean_dim"] == 32
    assert artifact.checkpoint.metadata["norm_stats_summary"]["action"]["mean_dim"] == 32
    assert artifact.checkpoint.metadata["selected_orbax_projection_candidate"]["paligemma_shapes"] == {
        "img_embedding_bias": [1152],
        "img_embedding_kernel": [14, 14, 3, 1152],
        "img_encoder_norm_bias": [1152],
        "img_encoder_norm_scale": [1152],
        "img_head_bias": [2048],
        "img_head_kernel": [1152, 2048],
        "img_pos_embedding": [1, 256, 1152],
        "llm_final_norm_scale": [2048],
        "llm_input_embedding": [257152, 2048],
    }
    assert artifact.checkpoint.metadata["paligemma_prefix_compatibility"]["compatible"] is True
    assert artifact.checkpoint.metadata["paligemma_prefix_compatibility"]["checks"]["prompt_vocab"] == {
        "compatible": True,
        "local": 257152,
        "orbax": 257152,
    }
    assert artifact.checkpoint.metadata["paligemma_prefix_compatibility"]["checks"]["prompt_restored_vocab_rows"] == {
        "compatible": True,
        "local_restored_rows": 512,
        "orbax_vocab": 257152,
    }
    assert artifact.checkpoint.metadata["paligemma_prefix_compatibility"]["checks"]["prompt_final_norm"] == {
        "compatible": True,
        "local": [2048],
        "orbax": [2048],
    }
    assert artifact.checkpoint.metadata["paligemma_prefix_compatibility"]["checks"]["image_encoder_norm_bias"] == {
        "compatible": True,
        "local": [1152],
        "orbax": [1152],
    }
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["available"] is True
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["total_param_key_count"] == 17
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["fully_restored_key_count"] == 16
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["partially_restored_key_count"] == 1
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_key_count"] == 0
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_estimated_fp32_bytes"] == 0
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_estimated_fp32_gib"] == 0.0
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_estimated_fp16_bytes"] == 0
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_estimated_fp16_gib"] == 0.0
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_restore_feasibility"] == "none"
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_by_feasibility"] == {}
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_by_llm_path"] == {}
    assert artifact.checkpoint.metadata["orbax_restore_coverage"]["not_implemented_llm_path_summaries"] == {}
    [partial_restore] = artifact.checkpoint.metadata["orbax_restore_coverage"]["partially_restored_keys"]
    assert partial_restore["key"] == "PaliGemma.llm.embedder.input_embedding"
    assert partial_restore["shape"] == [257152, 2048]
    assert partial_restore["module"] == "PaliGemma"
    assert partial_restore["reason"] == "local_prompt_encoder_restores_configured_prefix_rows_only"
    assert partial_restore["local_restored_rows"] == 512
    assert partial_restore["orbax_rows"] == 257152
    assert partial_restore["param_count"] == 257152 * 2048
    assert partial_restore["estimated_fp32_bytes"] == 257152 * 2048 * 4
    assert partial_restore["estimated_fp16_bytes"] == 257152 * 2048 * 2
    assert artifact.checkpoint.metadata["kai0_alignment_warnings"] == ["orbax_checkpoint_has_partial_restores"]
    assert artifact.checkpoint.metrics["orbax_restore_coverage_available"] == 1.0
    assert artifact.checkpoint.metrics["orbax_restore_total_param_key_count"] == 17.0
    assert artifact.checkpoint.metrics["orbax_restore_fully_restored_key_count"] == 16.0
    assert artifact.checkpoint.metrics["orbax_restore_partially_restored_key_count"] == 1.0
    assert artifact.checkpoint.metrics["orbax_restore_not_implemented_key_count"] == 0.0
    assert artifact.checkpoint.metrics["orbax_restore_not_implemented_estimated_fp32_bytes"] == 0.0
    assert artifact.checkpoint.metrics["orbax_restore_not_implemented_estimated_fp32_gib"] == 0.0
    assert artifact.checkpoint.metrics["orbax_restore_not_implemented_estimated_fp16_bytes"] == 0.0
    assert artifact.checkpoint.metrics["orbax_restore_not_implemented_estimated_fp16_gib"] == 0.0
    assert artifact.checkpoint.metrics["orbax_restore_covered_key_count_including_partial"] == 17.0
    assert artifact.checkpoint.metrics["orbax_restore_coverage_fraction_including_partial"] == 1.0
    assert artifact.checkpoint.metrics["steps_completed"] == 5
    assert artifact.checkpoint.metrics["pretrained_loaded_projection_key_count"] in {0.0, 8.0}
    assert artifact.checkpoint.metrics["pretrained_loaded_prompt_key_count"] in {0.0, 2.0}
    loaded_key_summaries = artifact.checkpoint.metadata["pretrained_loaded_key_summaries"]
    if artifact.checkpoint.metrics["pretrained_loaded_key_count"] > 0.0:
        assert len(loaded_key_summaries) == int(artifact.checkpoint.metrics["pretrained_loaded_key_count"])
        assert {item["category"] for item in loaded_key_summaries} == {
            "action_expert_projection",
            "paligemma_prompt",
            "paligemma_vision",
        }
        assert all(item["finite"] is True for item in loaded_key_summaries)
        assert any(item["key"] == "prefix_encoder.prompt_encoder.final_norm.weight" for item in loaded_key_summaries)
        assert any(item["key"] == "prefix_encoder.image_encoder.prefix_projection.0.bias" for item in loaded_key_summaries)
    assert artifact.checkpoint.metrics["policy_latent_dim"] == 144.0
    assert artifact.checkpoint.metrics["model_hidden_dim"] == 2048.0
    assert artifact.checkpoint.metrics["flow_matching"] == 1.0
    assert artifact.checkpoint.metrics["has_prefix_encoder"] == 1.0
    assert artifact.checkpoint.metrics["has_action_expert"] == 1.0
    assert artifact.checkpoint.metrics["pi05_prefix_suffix_split"] == 1.0
    assert artifact.checkpoint.metrics["padded_action_dim"] == 32.0
    assert artifact.checkpoint.metrics["uses_prompt_tokens"] == 1.0
    assert artifact.checkpoint.metrics["uses_local_siglip_like_encoder"] == 0.0
    assert artifact.checkpoint.metrics["uses_orbax_paligemma_vision_bridge"] == 1.0
    assert artifact.checkpoint.metrics["uses_local_gemma_like_encoder"] == 1.0
    assert artifact.checkpoint.metrics["discrete_state_input"] == 1.0
    assert artifact.checkpoint.metrics["prompt_input_shape_1"] == 200.0
    assert artifact.checkpoint.metrics["prompt_vocab_size"] == 257152.0
    assert artifact.checkpoint.metrics["prompt_restored_vocab_size"] == 512.0
    assert artifact.checkpoint.metrics["prompt_fallback_bucket_count"] == 8192.0
    assert artifact.checkpoint.metadata["prompt_tokenizer_backend"] == "byte_state_fallback"
    assert artifact.checkpoint.metrics["prompt_nonpadding_tokens"] > 0.0
    assert artifact.checkpoint.metrics["prefix_prompt_tokens"] == 200.0
    assert artifact.checkpoint.metrics["prefix_image_tokens"] > 0.0
    assert artifact.checkpoint.metrics["prefix_total_tokens"] > artifact.checkpoint.metrics["prefix_prompt_tokens"]
    assert artifact.checkpoint.metrics["loss_delta"] > 0.0


def test_kai0_training_loads_local_pretrained_checkpoint(tmp_path):
    base_profile = load_train_profile("pi05_arrange_flowers_table30v2")
    plugin = Kai0FrameworkPlugin()

    assert plugin.run_training(
        base_profile,
        exp_name="pretrained-source",
        batch_size=1,
        num_train_steps=1,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="2",
        data_source="synthetic",
    ) == 0
    source_model = tmp_path / "checkpoints/kai0/runs/pretrained-source/model.pt"
    profile = base_profile.model_copy(
        update={"checkpoint": Kai0CheckpointConfig(params_path=str(source_model))}
    )

    assert plugin.run_training(
        profile,
        exp_name="pretrained-consumer",
        batch_size=1,
        num_train_steps=1,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="2",
        data_source="synthetic",
    ) == 0

    artifact = TrainingArtifact.from_json(
        tmp_path / "checkpoints/kai0/runs/pretrained-consumer/training_artifact.json"
    )
    source_checkpoint = torch.load(source_model, map_location="cpu")

    assert artifact.checkpoint.metadata["pretrained_checkpoint_status"] == "loaded"
    assert artifact.checkpoint.metadata["pretrained_checkpoint_file"] == str(source_model)
    assert artifact.checkpoint.metadata["pretrained_checkpoint_loaded"] is True
    assert artifact.checkpoint.metrics["pretrained_checkpoint_requested"] == 1.0
    assert artifact.checkpoint.metrics["pretrained_checkpoint_loaded"] == 1.0
    assert artifact.checkpoint.metrics["pretrained_loaded_key_count"] == float(
        len(source_checkpoint["model_state_dict"])
    )


def test_kai0_training_reports_missing_orbax_dependency_for_orbax_pretrained_checkpoint(tmp_path, monkeypatch):
    base_profile = load_train_profile("pi05_arrange_flowers_table30v2")
    orbax_params = tmp_path / "orbax-checkpoint/params"
    orbax_params.mkdir(parents=True)
    (orbax_params / "_METADATA").write_text("{}", encoding="utf-8")
    profile = base_profile.model_copy(
        update={"checkpoint": Kai0CheckpointConfig(params_path=str(orbax_params.parent))}
    )
    plugin = Kai0FrameworkPlugin()
    monkeypatch.setattr(
        TorchBehaviorCloningTrainer,
        "_restore_orbax_checkpoint",
        staticmethod(lambda _path, **_kwargs: (_ for _ in ()).throw(ModuleNotFoundError("orbax"))),
    )

    assert plugin.run_training(
        profile,
        exp_name="unsupported-orbax-pretrained",
        batch_size=1,
        num_train_steps=1,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="2",
        data_source="synthetic",
    ) == 0

    artifact = TrainingArtifact.from_json(
        tmp_path / "checkpoints/kai0/runs/unsupported-orbax-pretrained/training_artifact.json"
    )
    assert artifact.checkpoint.metadata["pretrained_checkpoint_status"] == "missing_orbax_dependency"
    assert artifact.checkpoint.metadata["pretrained_checkpoint_file"] == str(orbax_params.parent)
    assert artifact.checkpoint.metrics["pretrained_checkpoint_loaded"] == 0.0


def test_kai0_orbax_projection_state_dict_transposes_jax_kernels():
    restored = {
        "params": {
            "action_in_proj": {
                "kernel": np.arange(32 * 1024, dtype=np.float32).reshape(32, 1024),
                "bias": np.arange(1024, dtype=np.float32),
            },
            "action_out_proj": {
                "kernel": np.arange(1024 * 32, dtype=np.float32).reshape(1024, 32),
                "bias": np.arange(32, dtype=np.float32),
            },
            "time_mlp_in": {
                "kernel": np.zeros((1024, 1024), dtype=np.float32),
                "bias": np.zeros((1024,), dtype=np.float32),
            },
            "time_mlp_out": {
                "kernel": np.ones((1024, 1024), dtype=np.float32),
                "bias": np.ones((1024,), dtype=np.float32),
            },
            "PaliGemma": {
                "llm": {
                    "embedder": {
                        "input_embedding": np.arange(512 * 2048, dtype=np.float32).reshape(512, 2048),
                    },
                },
            },
        }
    }

    state = TorchBehaviorCloningTrainer._orbax_projection_state_dict(restored)
    prompt_state = TorchBehaviorCloningTrainer._orbax_paligemma_prompt_state_dict(restored)

    assert state["action_expert.action_in_proj.weight"].shape == (1024, 32)
    assert state["action_expert.action_in_proj.bias"].shape == (1024,)
    assert state["action_expert.action_out_proj.weight"].shape == (32, 1024)
    assert state["action_expert.action_out_proj.bias"].shape == (32,)
    assert state["action_expert.time_mlp_in.weight"].shape == (1024, 1024)
    assert state["action_expert.time_mlp_out.weight"].shape == (1024, 1024)
    assert np.allclose(state["action_expert.action_in_proj.weight"], restored["params"]["action_in_proj"]["kernel"].T)
    assert prompt_state["prefix_encoder.prompt_encoder.token_embedding.weight"].shape == (512, 2048)
    assert np.allclose(
        prompt_state["prefix_encoder.prompt_encoder.token_embedding.weight"],
        restored["params"]["PaliGemma"]["llm"]["embedder"]["input_embedding"],
    )


def test_kai0_orbax_suffix_llm_parameter_bank_state_dict_maps_keys():
    restored = {
        "params": {
            "PaliGemma": {
                "llm": {
                    "final_norm_1": {
                        "Dense_0": {
                            "bias": np.zeros((3,), dtype=np.float16),
                            "kernel": np.zeros((2, 3), dtype=np.float16),
                        },
                    },
                    "layers": {
                        "attn": {
                            "attn_vec_einsum_1": {
                                "w": np.zeros((1, 2, 3, 4), dtype=np.float16),
                            },
                            "kv_einsum_1": {
                                "w": np.zeros((1, 2, 1, 4, 3), dtype=np.float16),
                            },
                            "q_einsum_1": {
                                "w": np.zeros((1, 2, 4, 3), dtype=np.float16),
                            },
                        },
                        "mlp_1": {
                            "gating_einsum": np.zeros((1, 2, 4, 5), dtype=np.float16),
                            "linear": np.zeros((1, 5, 4), dtype=np.float16),
                        },
                        "pre_attention_norm_1": {
                            "Dense_0": {
                                "bias": np.zeros((1, 3), dtype=np.float16),
                                "kernel": np.zeros((1, 4, 3), dtype=np.float16),
                            },
                        },
                        "pre_ffw_norm_1": {
                            "Dense_0": {
                                "bias": np.zeros((1, 3), dtype=np.float16),
                                "kernel": np.zeros((1, 4, 3), dtype=np.float16),
                            },
                        },
                    },
                },
            },
        },
    }

    state = TorchBehaviorCloningTrainer._orbax_suffix_llm_parameter_bank_state_dict(restored)

    assert set(state) == {
        "action_expert.suffix_llm.attn_kv_kernel",
        "action_expert.suffix_llm.attn_out_kernel",
        "action_expert.suffix_llm.attn_q_kernel",
        "action_expert.suffix_llm.final_norm_dense_bias",
        "action_expert.suffix_llm.final_norm_dense_kernel",
        "action_expert.suffix_llm.mlp_gating_kernel",
        "action_expert.suffix_llm.mlp_linear_kernel",
        "action_expert.suffix_llm.pre_attention_norm_dense_bias",
        "action_expert.suffix_llm.pre_attention_norm_dense_kernel",
        "action_expert.suffix_llm.pre_ffw_norm_dense_bias",
        "action_expert.suffix_llm.pre_ffw_norm_dense_kernel",
    }
    assert state["action_expert.suffix_llm.attn_q_kernel"].shape == (1, 2, 4, 3)
    assert state["action_expert.suffix_llm.mlp_gating_kernel"].dtype == np.float16


def test_kai0_orbax_prefix_llm_parameter_bank_state_dict_maps_keys():
    restored = {
        "params": {
            "PaliGemma": {
                "llm": {
                    "layers": {
                        "attn": {
                            "attn_vec_einsum": {
                                "w": np.zeros((1, 2, 3, 4), dtype=np.float16),
                            },
                            "kv_einsum": {
                                "w": np.zeros((1, 2, 1, 4, 3), dtype=np.float16),
                            },
                            "q_einsum": {
                                "w": np.zeros((1, 2, 4, 3), dtype=np.float16),
                            },
                        },
                        "mlp": {
                            "gating_einsum": np.zeros((1, 2, 4, 5), dtype=np.float16),
                            "linear": np.zeros((1, 5, 4), dtype=np.float16),
                        },
                        "pre_attention_norm": {
                            "scale": np.zeros((1, 4), dtype=np.float16),
                        },
                        "pre_ffw_norm": {
                            "scale": np.zeros((1, 4), dtype=np.float16),
                        },
                    },
                },
            },
        },
    }

    state = TorchBehaviorCloningTrainer._orbax_prefix_llm_parameter_bank_state_dict(restored)

    assert set(state) == {
        "prefix_encoder.prefix_llm.attn_kv_kernel",
        "prefix_encoder.prefix_llm.attn_out_kernel",
        "prefix_encoder.prefix_llm.attn_q_kernel",
        "prefix_encoder.prefix_llm.mlp_gating_kernel",
        "prefix_encoder.prefix_llm.mlp_linear_kernel",
        "prefix_encoder.prefix_llm.pre_attention_norm_scale",
        "prefix_encoder.prefix_llm.pre_ffw_norm_scale",
    }
    assert state["prefix_encoder.prefix_llm.attn_q_kernel"].shape == (1, 2, 4, 3)
    assert state["prefix_encoder.prefix_llm.mlp_gating_kernel"].dtype == np.float16


def test_kai0_plan_lists_local_orbax_checkpoint_candidates(tmp_path):
    profile = load_train_profile("pi05_put_the_books_back_table30v2_joint")
    candidate = (
        tmp_path
        / "checkpoints/kai0/runs"
        / profile.config_name
        / "old-run"
        / "123"
        / "params"
    )
    candidate.mkdir(parents=True)
    (candidate.parent / "_CHECKPOINT_METADATA").write_text("{}", encoding="utf-8")
    (candidate / "_METADATA").write_text(
        json.dumps(
            {
                "tree_metadata": {
                    "('params', 'PaliGemma', 'img', 'encoder', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [3, 3, 3, 1152]}
                    },
                    "('params', 'action_in_proj', 'kernel', 'value')": {
                        "value_metadata": {"write_shape": [4, 1024]}
                    },
                    "('params', 'action_in_proj', 'bias', 'value')": {
                        "value_metadata": {"write_shape": [128]}
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    plan = build_in_process_training_plan(profile, output_root=tmp_path, data_source="synthetic")

    [found] = plan["local_orbax_checkpoint_candidates"]
    assert found["step"] == 123
    assert found["checkpoint_dir"] == str(candidate.parent)
    assert found["params_path"] == str(candidate)
    assert found["train_state_path"] == str(candidate.parent / "train_state")
    assert found["params_summary"]["format"] == "orbax"
    assert found["params_summary"]["metadata_available"] is True
    assert found["params_summary"]["param_key_count"] == 3
    assert found["params_summary"]["top_modules"] == {"PaliGemma": 1, "action_in_proj": 2}
    assert found["params_summary"]["projection_shapes"] == {
        "action_in_proj": {"bias": [128], "kernel": [4, 1024]}
    }
    assert found["params_summary"]["shape_samples"][0]["shape"] == [3, 3, 3, 1152]


def test_kai0_training_writes_interval_checkpoints(tmp_path):
    profile = load_train_profile("pi05_arrange_flowers_table30v2").model_copy(
        update={
            "train": load_train_profile("pi05_arrange_flowers_table30v2").train.model_copy(
                update={"save_interval": 2, "keep_period": 2}
            )
        }
    )
    plugin = Kai0FrameworkPlugin()

    exit_code = plugin.run_training(
        profile,
        exp_name="interval-checkpoints",
        batch_size=1,
        num_train_steps=5,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    )

    run_dir = tmp_path / "checkpoints/kai0/runs/interval-checkpoints"
    legacy_run_dir = tmp_path / "checkpoints/kai0/runs/pi05_arrange_flowers_table30v2/interval-checkpoints"
    artifact = TrainingArtifact.from_json(run_dir / "training_artifact.json")

    assert exit_code == 0
    assert (run_dir / "2/model.pt").is_file()
    assert (run_dir / "4/model.pt").is_file()
    assert (run_dir / "5/model.pt").is_file()
    assert (run_dir / "latest_step.txt").read_text(encoding="utf-8") == "5"
    saved_checkpoint = torch.load(run_dir / "5/model.pt", map_location="cpu")
    assert saved_checkpoint["optimizer_state_dict"] is not None
    assert (run_dir / "5/_CHECKPOINT_METADATA").is_file()
    assert (run_dir / "5/assets/norm_stats.json").is_file()
    assert (run_dir / "5/params/model.pt").is_file()
    assert (run_dir / "5/train_state/optimizer.pt").is_file()
    assert (run_dir / "5/metadata.pt").is_file()
    assert (run_dir / "norm_stats.json").is_file()
    assert artifact.checkpoint.metadata["norm_stats_path"] == str(run_dir / "norm_stats.json")
    assert artifact.checkpoint.metadata["norm_stats_summary"]["state"]["mean_dim"] == 7
    assert artifact.checkpoint.metadata["norm_stats_summary"]["action"]["mean_dim"] == 7
    assert artifact.checkpoint.metadata["norm_stats_state_dim"] == 7
    assert artifact.checkpoint.metadata["norm_stats_action_dim"] == 7
    assert artifact.checkpoint.metadata["norm_stats_match_original_state_dim"] is True
    assert artifact.checkpoint.metadata["norm_stats_match_original_action_dim"] is True
    assert (legacy_run_dir / "2/model.pt").is_file()
    assert (legacy_run_dir / "4/model.pt").is_file()
    assert (legacy_run_dir / "5/model.pt").is_file()
    assert (legacy_run_dir / "5/_CHECKPOINT_METADATA").is_file()
    assert (legacy_run_dir / "5/assets/norm_stats.json").is_file()
    assert (legacy_run_dir / "model.pt").is_file()
    assert (legacy_run_dir / "training_artifact.json").is_file()
    assert (legacy_run_dir / "metrics.jsonl").is_file()
    assert (legacy_run_dir / "norm_stats.json").is_file()
    assert (legacy_run_dir / "wandb_id.txt").read_text(encoding="utf-8") == "interval-checkpoints"
    assert artifact.checkpoint.metadata["saved_checkpoints"] == [
        str(run_dir / "2/model.pt"),
        str(run_dir / "4/model.pt"),
        str(run_dir / "5/model.pt"),
    ]
    assert artifact.checkpoint.metadata["kai0_style_checkpoints"] == [
        str(tmp_path / "checkpoints/kai0/pi05_arrange_flowers_table30v2/interval-checkpoints/2/model.pt"),
        str(tmp_path / "checkpoints/kai0/pi05_arrange_flowers_table30v2/interval-checkpoints/4/model.pt"),
        str(tmp_path / "checkpoints/kai0/pi05_arrange_flowers_table30v2/interval-checkpoints/5/model.pt"),
    ]
    assert artifact.checkpoint.metadata["legacy_kai0_checkpoints"] == [
        str(legacy_run_dir / "2/model.pt"),
        str(legacy_run_dir / "4/model.pt"),
        str(legacy_run_dir / "5/model.pt"),
    ]
    assert (run_dir / "metrics.jsonl").is_file()


def test_kai0_training_prunes_non_period_checkpoints(tmp_path):
    base_profile = load_train_profile("pi05_arrange_flowers_table30v2")
    profile = base_profile.model_copy(
        update={"train": base_profile.train.model_copy(update={"save_interval": 2, "keep_period": 3})}
    )
    plugin = Kai0FrameworkPlugin()

    assert plugin.run_training(
        profile,
        exp_name="pruned-checkpoints",
        batch_size=1,
        num_train_steps=7,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    ) == 0

    run_dir = tmp_path / "checkpoints/kai0/runs/pruned-checkpoints"
    assert sorted(path.name for path in run_dir.iterdir() if path.is_dir() and path.name.isdigit()) == ["6", "7"]


def test_kai0_training_resume_scans_numeric_checkpoints_without_marker(tmp_path):
    base_profile = load_train_profile("pi05_arrange_flowers_table30v2")
    first_profile = base_profile.model_copy(
        update={"train": base_profile.train.model_copy(update={"save_interval": 2, "keep_period": 2})}
    )
    plugin = Kai0FrameworkPlugin()

    assert plugin.run_training(
        first_profile,
        exp_name="resume-without-marker",
        batch_size=1,
        num_train_steps=3,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    ) == 0
    (tmp_path / "checkpoints/kai0/runs/resume-without-marker/latest_step.txt").unlink()

    resume_profile = base_profile.model_copy(
        update={"train": base_profile.train.model_copy(update={"overwrite": False, "resume": True, "save_interval": 2})}
    )
    assert plugin.run_training(
        resume_profile,
        exp_name="resume-without-marker",
        batch_size=1,
        num_train_steps=4,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    ) == 0

    artifact = TrainingArtifact.from_json(
        tmp_path / "checkpoints/kai0/runs/resume-without-marker/training_artifact.json"
    )
    assert artifact.checkpoint.metrics["start_step"] == 3.0


def test_kai0_training_refuses_existing_run_without_overwrite_or_resume(tmp_path):
    base_profile = load_train_profile("pi05_arrange_flowers_table30v2")
    plugin = Kai0FrameworkPlugin()

    assert plugin.run_training(
        base_profile,
        exp_name="existing-run",
        batch_size=1,
        num_train_steps=1,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="2",
        data_source="synthetic",
    ) == 0

    profile = base_profile.model_copy(
        update={"train": base_profile.train.model_copy(update={"overwrite": False, "resume": False})}
    )
    with pytest.raises(RuntimeError, match="training output already exists"):
        plugin.run_training(
            profile,
            exp_name="existing-run",
            batch_size=1,
            num_train_steps=1,
            num_workers=0,
            output_root=tmp_path,
            synthetic_episodes="2",
            data_source="synthetic",
        )


def test_kai0_training_resumes_from_latest_checkpoint(tmp_path):
    base_profile = load_train_profile("pi05_arrange_flowers_table30v2")
    first_profile = base_profile.model_copy(
        update={"train": base_profile.train.model_copy(update={"save_interval": 2})}
    )
    plugin = Kai0FrameworkPlugin()

    assert plugin.run_training(
        first_profile,
        exp_name="resume-run",
        batch_size=1,
        num_train_steps=3,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    ) == 0

    resume_profile = base_profile.model_copy(
        update={"train": base_profile.train.model_copy(update={"overwrite": False, "resume": True, "save_interval": 2})}
    )
    assert plugin.run_training(
        resume_profile,
        exp_name="resume-run",
        batch_size=1,
        num_train_steps=5,
        num_workers=0,
        output_root=tmp_path,
        synthetic_episodes="3",
        data_source="synthetic",
    ) == 0

    run_dir = tmp_path / "checkpoints/kai0/runs/resume-run"
    artifact = TrainingArtifact.from_json(run_dir / "training_artifact.json")

    assert (run_dir / "latest_step.txt").read_text(encoding="utf-8") == "5"
    assert (run_dir / "5/model.pt").is_file()
    assert artifact.checkpoint.metrics["resumed"] == 1.0
    assert artifact.checkpoint.metrics["start_step"] == 3.0
    assert artifact.checkpoint.metrics["steps_completed"] == 5.0


def test_kai0_lerobot_adapter_reads_real_video_and_next_state_labels():
    profile = load_train_profile("pi05_put_the_books_back_table30v2_joint")
    episodes = LeRobotAdapter(
        max_episodes=1,
        max_steps=16,
        action_dim=profile.action.action_dim,
        action_representation=profile.action.representation,
        control_mode=profile.action.control_mode,
        robot_family=profile.data.robot_family,
        task_family=profile.data.task_family,
        dataset_id=profile.data.dataset_id or profile.config_name,
        prompt=profile.data.default_prompt,
        fps=profile.data.fps,
        image_map=profile.data.image_map,
        label_source=profile.action.label_source,
        use_next_state_as_action=profile.action.use_next_state_as_action,
        use_delta_joint_actions=profile.action.use_delta_joint_actions,
        action_horizon=profile.model.action_horizon,
    ).to_ir(profile.data.dataset_path)

    episode = episodes[0]
    assert episode.action_semantics.horizon == profile.model.action_horizon
    for stream_name in ["front_rgb", "wrist_rgb", "right_wrist_rgb"]:
        stream = episode.streams[stream_name]
        frames = stream.as_array()
        assert frames.shape == (16, 16, 16, 3)
        assert frames.mean() > 1.0
        assert stream.metadata["placeholder"] is False

    state = episode.streams["state"].as_array("float32")
    action = episode.streams["action"].as_array("float32")
    assert episode.metadata["label_source"] == "state_next"
    assert episode.metadata["action_source_column"] == "state_next"
    assert episode.metadata["action_representation"] == "joint_position"
    assert episode.streams["action"].metadata["source_column"] == "state_next"
    assert episode.streams["action"].metadata["label_source"] == "state_next"
    assert episode.streams["action"].metadata["use_next_state_as_action"] is True
    assert np.allclose(action[0], state[1])


def test_kai0_real_video_training_uses_pixel_windows(tmp_path):
    profile = load_train_profile("pi05_put_the_books_back_table30v2_joint")
    plugin = Kai0FrameworkPlugin()

    exit_code = plugin.run_training(
        profile,
        exp_name="real-video-pixels",
        batch_size=2,
        num_train_steps=3,
        num_workers=0,
        output_root=tmp_path,
        data_source="real",
        max_episodes="1",
        max_steps="64",
        image_height="16",
        image_width="16",
    )

    artifact = TrainingArtifact.from_json(tmp_path / "checkpoints/kai0/runs/real-video-pixels/training_artifact.json")

    assert exit_code == 0
    assert artifact.adapter_stats["real_dataset"] is True
    assert artifact.adapter_stats["image_height"] == 16
    assert artifact.adapter_stats["image_width"] == 16
    assert artifact.adapter_stats["image_resolution_source"] == "override"
    assert artifact.adapter_stats["action_horizon"] == profile.model.action_horizon
    assert artifact.adapter_stats["action_representation"] == profile.action.representation
    assert artifact.adapter_stats["control_mode"] == profile.action.control_mode
    assert artifact.adapter_stats["label_source"] == profile.action.label_source
    assert artifact.adapter_stats["use_next_state_as_action"] is True
    assert artifact.adapter_stats["use_delta_joint_actions"] is False
    assert artifact.checkpoint.metadata["norm_stats_summary"]["state"]["mean_dim"] == 14
    assert artifact.checkpoint.metadata["norm_stats_summary"]["action"]["mean_dim"] == 14
    assert artifact.checkpoint.metadata["norm_stats_state_dim"] == 14
    assert artifact.checkpoint.metadata["norm_stats_action_dim"] == 14
    assert artifact.checkpoint.metadata["norm_stats_match_original_state_dim"] is True
    assert artifact.checkpoint.metadata["norm_stats_match_original_action_dim"] is True
    assert artifact.checkpoint.metadata["image_height"] == 16
    assert artifact.checkpoint.metadata["image_width"] == 16
    assert artifact.checkpoint.metadata["image_resolution_source"] == "override"
    assert artifact.checkpoint.metrics["num_training_windows"] > artifact.adapter_stats["episodes"]
    assert artifact.checkpoint.metrics["input_dim"] > profile.data.state_dim * profile.model.action_horizon
    assert artifact.checkpoint.metrics["image_input_shape_1"] == 3
    assert artifact.checkpoint.metrics["target_shape_1"] == 50
    assert artifact.checkpoint.metrics["target_shape_2"] == 32
    assert artifact.checkpoint.metrics["prompt_input_shape_1"] == 200
    assert artifact.checkpoint.metrics["prompt_nonpadding_tokens"] > 0
    assert artifact.checkpoint.metrics["prefix_camera_count"] == 3
    assert artifact.checkpoint.metrics["prefix_image_tokens"] == 3
    assert artifact.checkpoint.metrics["prefix_total_tokens"] > artifact.checkpoint.metrics["prefix_prompt_tokens"]
    assert artifact.checkpoint.metrics["original_action_dim"] == 14
    assert artifact.checkpoint.metrics["loss_delta"] > 0.0


def test_kai0_train_cli_runs_in_process_smoke(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "robo_train.cli.train",
            "--framework",
            "kai0",
            "pi05_arrange_flowers_table30v2",
            "--exp_name",
            "cli-in-process",
            "--batch_size",
            "1",
            "--num_train_steps",
            "1",
            "--num_workers",
            "0",
            "--backend-option",
            f"output_root={tmp_path}",
            "--backend-option",
            "synthetic_episodes=2",
            "--backend-option",
            "max_steps=52",
            "--backend-option",
            "image_height=16",
            "--backend-option",
            "image_width=16",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": f"{Path.cwd() / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"},
    )

    assert result.returncode == 0
    assert (tmp_path / "checkpoints/kai0/runs/cli-in-process/training_artifact.json").is_file()
    assert "Kai0 in-process training completed" in result.stdout


def test_top_level_kai0_compatible_train_scripts_call_local_launcher():
    expected_scripts = {
        "train_arrange_flowers.sh",
        "train_arrange_flowers_encode.sh",
        "train_arrange_flowers_sparse.sh",
        "train_arrange_flowers_table30v2.sh",
        "train_put_the_books_back_table30v2.sh",
        "train_put_the_books_back_table30v2_joint.sh",
        "train_put_the_books_back_table30v2_joint_delta.sh",
        "train_pytorch.sh",
    }

    scripts_dir = Path("scripts/frameworks/kai0")
    assert {path.name for path in scripts_dir.glob("train_*.sh")} == expected_scripts
    for script in scripts_dir.glob("train_*.sh"):
        text = script.read_text(encoding="utf-8")
        assert "robo_train.cli.train --framework kai0" in text
        assert "kai0/tools_charles" not in text
        assert "cd /data/" not in text
        assert "/../../.." in text


def test_kai0_bootstrap_does_not_resolve_external_python():
    bootstrap = Path("scripts/frameworks/kai0/_bootstrap.sh").read_text(encoding="utf-8")

    assert "source_root" not in bootstrap
    assert "CONDA_PYTHON" not in bootstrap
    assert "/opt/conda/bin/python" not in bootstrap

    result = subprocess.run(
        [
            "bash",
            "-lc",
            "source scripts/frameworks/kai0/_bootstrap.sh; resolve_project_python \"$PWD\"",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.strip() in {"python", str(Path.cwd() / ".venv/bin/python")}

    rejected = subprocess.run(
        [
            "bash",
            "-lc",
            "source scripts/frameworks/kai0/_bootstrap.sh; PYTHON_BIN=/opt/conda/bin/python resolve_project_python \"$PWD\"",
        ],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
    )
    assert rejected.returncode == 2
    assert "must point inside" in rejected.stderr


def test_table30v2_shell_selects_single_card_defaults():
    result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    payload = json.loads(result.stdout)

    assert payload["experiment"]["experiment_id"] == "run1-put-books-back-table30v2-joint-50000step-1card-bs8"
    assert payload["experiment"]["trainer"]["batch_size"] == 8
    assert payload["experiment"]["trainer"]["kwargs"]["num_workers"] == 2
    assert payload["training"]["mode"] == "in_process"


def test_table30v2_shell_accepts_cuda_visible_typo():
    result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "CUDA_VISIBEL_DEVICES": "0"},
    )
    payload = json.loads(result.stdout)

    assert payload["experiment"]["experiment_id"] == "run1-put-books-back-table30v2-joint-50000step-1card-bs8"
    assert payload["experiment"]["trainer"]["batch_size"] == 8


def test_table30v2_shell_scales_two_card_defaults():
    result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1"},
    )
    payload = json.loads(result.stdout)

    assert payload["experiment"]["experiment_id"] == "run1-put-books-back-table30v2-joint-50000step-2card-bs64"
    assert payload["experiment"]["trainer"]["batch_size"] == 64
    assert payload["experiment"]["trainer"]["kwargs"]["num_workers"] == 8


def test_table30v2_shell_preserves_eight_card_defaults():
    result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"},
    )
    payload = json.loads(result.stdout)

    assert payload["experiment"]["experiment_id"] == "run1-put-books-back-table30v2-joint-50000step-8card-bs256"
    assert payload["experiment"]["trainer"]["batch_size"] == 256
    assert payload["experiment"]["trainer"]["kwargs"]["num_workers"] == 32


def test_table30v2_shell_accepts_num_workers_env_override():
    result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "NUM_WORKERS": "32"},
    )
    payload = json.loads(result.stdout)

    assert payload["experiment"]["trainer"]["batch_size"] == 256
    assert payload["experiment"]["trainer"]["kwargs"]["num_workers"] == 32


def test_table30v2_shell_preserves_explicit_train_args():
    result = subprocess.run(
        [
            "bash",
            "scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh",
            "--dry-run",
            "--json",
            "--exp_name",
            "manual-run",
            "--batch_size",
            "4",
            "--num_workers",
            "1",
        ],
        cwd=Path.cwd(),
        check=True,
        text=True,
        capture_output=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    payload = json.loads(result.stdout)

    assert payload["experiment"]["experiment_id"] == "manual-run"
    assert payload["experiment"]["trainer"]["batch_size"] == 4
    assert payload["experiment"]["trainer"]["kwargs"]["num_workers"] == 1
