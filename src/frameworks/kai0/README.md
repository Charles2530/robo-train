# Kai0 Framework Plugin

This directory adapts Kai0-style training profiles to Robo-Train's local,
in-process training stack. It does not depend on external Kai0 code, resolve an
external checkout, or call a separate backend process.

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
  - Does not execute training or apply command-line overrides.

- `profile_to_experiment_config.py`
  - Converts a resolved Kai0 profile into shared Robo-Train objects:
    `ExperimentConfig`, `DatasetManifest`, `PolicyConfig`, and `TrainerConfig`.
  - Produces JSON-friendly dry-run payload metadata.

- `in_process_training.py`
  - Builds the dry-run training plan used by the CLI.
  - Runs the local training path with real LeRobot data,
    `EpisodeProcessorPipeline`, `TorchBehaviorCloningTrainer`, and
    `TrainingArtifact`.
  - Owns log and artifact paths for Kai0 runs.

- `framework_adapter.py`
  - Implements the generic `FrameworkPlugin` protocol.
  - Wires profile loading, config conversion, dry-run payloads, and
    in-process training together.
  - Registers `kai0` in `FRAMEWORK_REGISTRY`.

## Config Shape

Kai0 tasks are built from three config layers:

1. Shared model config: `configs/base/model/*.yaml`
2. Dataset/robot config: `configs/datasets/<dataset>/<robot>.yaml`
3. Framework config: `configs/frameworks/kai0/base/*.yaml`
4. Task/action override: `configs/frameworks/kai0/tasks/*.yaml`

Unsupported dataset/framework combinations should fail during profile loading,
before training starts.
