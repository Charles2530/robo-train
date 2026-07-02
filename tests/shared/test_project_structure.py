from pathlib import Path

import tomllib

import robo_train
from robo_train.schema.dataset_manifest import DatasetManifest
from robo_train.schema.experiment_config import DatasetConfig, ExperimentConfig, PolicyConfig, TrainerConfig
from robo_train.schema.model_family_training_profile import TrainingProfile


def test_package_metadata_uses_robo_train_name():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["name"] == "robo-train"
    assert Path("src/robo_train").is_dir()
    assert Path("src/frameworks").is_dir()
    assert "frameworks*" in pyproject["tool"]["setuptools"]["packages"]["find"]["include"]
    assert not Path("uefs").exists()
    assert robo_train.__version__


def test_mvp_package_focuses_on_data_and_training_infra():
    expected_dirs = {"data", "schema", "scripts", "training"}
    package_dirs = {
        path.name
        for path in Path("src/robo_train").iterdir()
        if path.is_dir() and not path.name.startswith("__") and not path.name.startswith(".")
    }

    assert expected_dirs <= package_dirs
    assert "frameworks" not in package_dirs
    assert {"runtime", "envs", "eval", "train_deploy_alignment", "model", "trainer"}.isdisjoint(package_dirs)


def test_mvp_dependencies_do_not_include_runtime_server_stack():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = "\n".join(pyproject["project"]["dependencies"])

    assert "fastapi" not in deps
    assert "uvicorn" not in deps
    assert "httpx" not in deps


def test_source_files_use_specific_control_surface_names():
    forbidden_files = [
        "src/frameworks/base.py",
        "src/frameworks/registry.py",
        "src/frameworks/backend_env.py",
        "src/frameworks/kai0/backend_launcher.py",
        "src/frameworks/kai0/profile_conversion.py",
        "src/frameworks/kai0/profile_loader.py",
        "src/robo_train/data/adapters/synthetic_adapter.py",
        "src/robo_train/data/processors/batch_builder.py",
        "src/robo_train/data/processors/pipeline.py",
        "src/robo_train/training/algorithm_registry.py",
        "src/robo_train/training/loss_registry.py",
        "src/robo_train/schema/training_profile.py",
        "src/robo_train/schema/stream.py",
    ]
    for path in forbidden_files:
        assert not Path(path).exists(), f"ambiguous source file should stay removed: {path}"
    assert not list(Path("src/frameworks/kai0").glob("kai0_*.py")), "kai0 package files should not repeat kai0_ prefix"

    required_shared_helpers = [
        "src/frameworks/backend_subprocess_runner.py",
        "src/frameworks/backend_input_preflight.py",
        "src/frameworks/backend_runtime_env_payload.py",
        "src/frameworks/runtime_path_list.py",
    ]
    for path in required_shared_helpers:
        assert Path(path).is_file(), f"shared backend helper missing: {path}"


def test_framework_mapping_doc_covers_reference_projects():
    text = Path("docs/framework_mapping.md").read_text(encoding="utf-8")

    for expected in [
        "StarVLA",
        "training infra",
        "data infra",
        "LightX2V",
        "LeRobot",
        "robomimic",
        "DatasetManifest",
        "ExperimentConfig",
        "DataView",
        "LossProfile",
        "EmbodimentProfile",
        "Protocol-first",
        "FrameGraph",
        "SceneCard",
        "VLADataView",
        "Policy3DDataView",
        "WorldModelDataView",
    ]:
        assert expected in text


def test_experiment_config_schema_validates_minimal_synthetic_config():
    config = ExperimentConfig(
        experiment_id="robo-train-synthetic-bc-test",
        datasets=[
            DatasetConfig(
                manifest=DatasetManifest(
                    dataset_id="synthetic_test",
                    name="Synthetic Pick Place",
                    source_framework="robo_train.synthetic",
                    source_uri="memory://synthetic",
                    task_families=["pick_place"],
                    robot_families=["franka"],
                    splits={"train": 1.0},
                )
            )
        ],
        training_profile=TrainingProfile.default_vla(embodiment_profile="franka_single_arm"),
        policy=PolicyConfig(policy_type="unified_mock"),
        trainer=TrainerConfig(algorithm="behavior_cloning"),
    )

    assert config.experiment_id == "robo-train-synthetic-bc-test"
    assert config.datasets[0].manifest.dataset_id == "synthetic_test"
    assert config.policy.policy_type == "unified_mock"
    assert config.trainer.algorithm == "behavior_cloning"


def test_family_training_profiles_validate_in_experiment_configs():
    configs = [
        ExperimentConfig(experiment_id="test-vla", datasets=[_synthetic_dataset()], training_profile=TrainingProfile.default_vla()),
        ExperimentConfig(
            experiment_id="test-policy3d",
            datasets=[_synthetic_dataset()],
            training_profile=TrainingProfile.default_policy3d(),
        ),
        ExperimentConfig(
            experiment_id="test-world-model",
            datasets=[_synthetic_dataset()],
            training_profile=TrainingProfile.default_world_model(),
        ),
    ]

    for config, data_profile in zip(configs, ["vla", "policy_3d", "world_model"], strict=True):
        assert config.training_profile.data_profile == data_profile


def _synthetic_dataset() -> DatasetConfig:
    return DatasetConfig(
        manifest=DatasetManifest(
            dataset_id="synthetic_test",
            name="Synthetic",
            source_framework="robo_train.synthetic",
            source_uri="memory://synthetic",
            task_families=["pick_place"],
            robot_families=["franka"],
            splits={"train": 1.0},
        )
    )
