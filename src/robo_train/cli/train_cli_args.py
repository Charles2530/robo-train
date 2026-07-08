"""Command-line argument parsing for the unified train entrypoint."""

from __future__ import annotations

import argparse

from frameworks import FRAMEWORK_REGISTRY


def parse_train_cli_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse unified training CLI arguments."""
    parser = argparse.ArgumentParser(description="Unified training framework launcher")
    parser.add_argument("profile", help="Framework profile name, config name, or script name")
    parser.add_argument("--framework", required=True, choices=FRAMEWORK_REGISTRY.names())
    parser.add_argument("--dry-run", action="store_true", help="Resolve and print the train payload")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument(
        "--backend-option",
        dest="backend_options",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        type=parse_backend_option,
        help="Pass a framework-specific backend option",
    )
    parser.add_argument("--exp_name", "--exp-name", dest="exp_name")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int)
    parser.add_argument("--num_train_steps", "--num-train-steps", dest="num_train_steps", type=int)
    parser.add_argument("--num_workers", "--num-workers", dest="num_workers", type=int)
    parser.add_argument("--log_interval", "--log-interval", dest="log_interval", type=int)
    parser.add_argument("--save_interval", "--save-interval", dest="save_interval", type=int)
    parser.add_argument("--keep_period", "--keep-period", dest="keep_period", type=int)
    parser.add_argument("--fsdp_devices", "--fsdp-devices", dest="fsdp_devices", type=int)
    parser.add_argument("--overwrite", dest="overwrite", action="store_true", default=None)
    parser.add_argument("--no-overwrite", dest="overwrite", action="store_false")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--wandb-enabled", "--wandb_enabled", dest="wandb_enabled", action="store_true", default=None)
    parser.add_argument("--no-wandb-enabled", dest="wandb_enabled", action="store_false")
    parser.add_argument("--check-inputs", action="store_true", help="Require dataset/checkpoint paths to exist")
    args = parser.parse_args(argv)
    args.backend_options = dict(args.backend_options)
    return args


def parse_backend_option(raw: str) -> tuple[str, str]:
    """Parse one framework-specific backend option."""
    key, sep, value = raw.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError("backend options must use KEY=VALUE")
    return key.replace("-", "_"), value
