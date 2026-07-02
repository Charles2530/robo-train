# Kai0 Framework Plugin

This directory adapts Robo-Train configs to the real Kai0/OpenPI training
backend. Kai0 source code remains read-only in `/data/buaa/code/djy/kai0`.

## File Responsibilities

- `train_profile_schema.py`
  - Defines the Pydantic schema for a resolved Kai0 profile.
  - Owns Kai0-specific config sections: `profile`, `launcher`, `model`, `data`,
    `action`, `checkpoint`, `train`, and `env`.
  - Validates dataset/framework compatibility, for example rejecting a dataset
    whose `supported_frameworks` does not include `kai0`.

- `train_profile_loader.py`
  - Lists and loads YAML profiles from `configs/frameworks/kai0/tasks/`.
  - Resolves layered `defaults`, including dataset/robot configs from
    `configs/datasets/<dataset>/<robot>.yaml`.
  - Does not build commands, touch files, or apply training overrides.

- `profile_to_experiment_config.py`
  - Converts a resolved Kai0 profile into shared Robo-Train objects:
    `ExperimentConfig`, `DatasetManifest`, `PolicyConfig`, and `TrainerConfig`.
  - Produces JSON-friendly dry-run payload metadata.
  - Does not know how to execute Kai0.

- `runtime_environment.py`
  - Builds Kai0/OpenPI subprocess env and Kai0-specific dry-run env summary keys.

- `train_command.py`
  - Builds the concrete JAX or PyTorch train command.

- `dataset_preparation.py`
  - Handles Kai0-specific arrange-flowers encode dataset preparation.

- `source_checkout.py`
  - Resolves the Kai0/OpenPI source checkout and Python/torchrun executables.

- `training_launch.py`
  - Assembles dataset path, checkpoint path, env, command, preflight warnings,
    and log path into a launch spec.
  - Reuses shared helpers from `src/frameworks/` for input preflight and
    subprocess execution.

- `framework_adapter.py`
  - Implements the generic `FrameworkPlugin` protocol.
  - Wires profile loading, config conversion, and training launch together.
  - Registers `kai0` in `FRAMEWORK_REGISTRY`.

## Config Shape

Kai0 tasks are built from three config layers:

1. Shared model config: `configs/base/model/*.yaml`
2. Dataset/robot config: `configs/datasets/<dataset>/<robot>.yaml`
3. Framework/backend config: `configs/frameworks/kai0/base/*.yaml`
4. Task/action override: `configs/frameworks/kai0/tasks/*.yaml`

Unsupported dataset/framework combinations should fail during profile loading,
before any backend process is launched.
