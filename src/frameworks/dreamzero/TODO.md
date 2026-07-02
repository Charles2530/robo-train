# DreamZero Placeholder

TODO: add a DreamZero/WAM framework plugin after the real backend command,
profile schema, dataset contract, and checkpoint format are defined.

Expected future shape:

- `dreamzero_train_profile_schema.py`
- `dreamzero_train_profile_loader.py`
- `dreamzero_profile_to_experiment_config.py`
- `dreamzero_runtime_environment.py`
- `dreamzero_train_command.py`
- `dreamzero_training_launch.py`
- `plugin.py`

Do not register a partial DreamZero plugin in `FRAMEWORK_REGISTRY` until
`--dry-run` and real launch behavior are both specified.
