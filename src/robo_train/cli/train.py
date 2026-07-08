"""Unified framework training CLI."""

from __future__ import annotations

from frameworks import FRAMEWORK_REGISTRY
from frameworks.backend_input_preflight import require_backend_payload_inputs
from robo_train.cli.train_cli_args import parse_train_cli_args
from robo_train.cli.train_payload_output import print_train_payload
from robo_train.cli.train_profile_overrides import apply_train_cli_overrides


def main(argv: list[str] | None = None) -> None:
    """Run the unified training CLI."""
    args = parse_train_cli_args(argv)
    plugin = FRAMEWORK_REGISTRY.get(args.framework)
    profile = apply_train_cli_overrides(plugin.load_profile(args.profile), args)
    payload = plugin.build_launch_payload(
        profile,
        exp_name=args.exp_name,
        batch_size=args.batch_size,
        num_train_steps=args.num_train_steps,
        num_workers=args.num_workers,
        dry_run=args.dry_run,
        **args.backend_options,
    )

    if args.dry_run:
        print_train_payload(payload, as_json=args.as_json)
        return
    if args.check_inputs:
        require_backend_payload_inputs(payload)
    raise SystemExit(
        plugin.run_training(
            profile,
            exp_name=args.exp_name,
            batch_size=args.batch_size,
            num_train_steps=args.num_train_steps,
            num_workers=args.num_workers,
            **args.backend_options,
        )
    )


if __name__ == "__main__":
    main()
