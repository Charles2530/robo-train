"""Kai0 dataset preprocessing helpers."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Mapping

from frameworks.kai0.project_paths import resolve_project_path
from frameworks.kai0.source_checkout import resolve_kai0_python
from frameworks.kai0.train_profile_schema import Kai0TrainProfile


ENCODE_VARIANTS = {
    "ffmpeg_gop2",
    "ffmpeg_gop8",
    "ffmpeg_gop16",
    "ffmpeg_gop30",
    "pyav_g2",
    "pyav_g8",
    "pyav_g16",
    "pyav_g30",
}


def prepare_kai0_encode_dataset(
    profile: Kai0TrainProfile,
    source: Path,
    env: Mapping[str, str],
    *,
    encode_variant: str,
    env_overrides: Mapping[str, str] | None,
) -> Path:
    """Prepare a Kai0 arrange-flowers dataset with a selected video encoding."""
    variant = resolve_kai0_encode_variant(encode_variant)
    src_dataset = resolve_project_path((env_overrides or {}).get("SRC_DATASET", "datasets/temp/arrange_flowers_v2.1"))
    if not (src_dataset / "videos").is_dir():
        sparse = resolve_project_path("datasets/temp/arrange_flowers_v2.1_sparse")
        if (sparse / "videos").is_dir():
            src_dataset = sparse
    bench_dir = resolve_project_path((env_overrides or {}).get("BENCH_DIR", "video_encode_bench_arrange_flowers"))
    encode_mp4 = bench_dir / f"{variant}.mp4"
    dst = resolve_project_path(f"datasets/temp/arrange_flowers_encode_{variant}")
    executable = resolve_kai0_python(profile, source=source)
    cmd = [
        executable,
        "scripts/prepare_arrange_flowers_encode_dataset.py",
        "--src",
        str(src_dataset),
        "--encode-mp4",
        str(encode_mp4),
        "--dst",
        str(dst),
    ]
    if (env_overrides or {}).get("PREP_FORCE") == "1":
        cmd.append("--force")
    result = subprocess.run(cmd, cwd=source, env=dict(env), text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    last_line = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else str(dst)
    return Path(last_line).resolve()


def resolve_kai0_encode_variant(raw: str) -> str:
    """Normalize and validate a Kai0 video encode variant."""
    variant = raw.removesuffix(".mp4")
    if variant in {"2", "8", "16", "30"}:
        variant = f"ffmpeg_gop{variant}"
    if variant not in ENCODE_VARIANTS:
        known = ", ".join(sorted(ENCODE_VARIANTS))
        raise ValueError(f"unknown encode variant {raw!r}; expected one of: {known}")
    return variant
