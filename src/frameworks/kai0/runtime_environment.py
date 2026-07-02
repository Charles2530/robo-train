"""Kai0 runtime environment construction and dry-run env summaries."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

from frameworks.runtime_path_list import prepend_path_entries, prepend_path_entry
from frameworks.kai0.project_paths import PROJECT_ROOT
from frameworks.kai0.train_profile_schema import Kai0TrainProfile


KAI0_ENV_SUMMARY_KEYS = {
    "FFMPEG_HOME",
    "JAX_PLATFORMS",
    "KAI0_ROOT",
    "OPENPI_VIDEO_BACKEND",
    "TASK_A_ROOT",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
}


def build_kai0_runtime_env(
    profile: Kai0TrainProfile,
    source: Path,
    *,
    env_overrides: Mapping[str, str] | None,
) -> dict[str, str]:
    """Build the environment passed to Kai0 backend subprocesses."""
    env = os.environ.copy()
    for key, value in profile.env.items():
        env.setdefault(key, value)
    if env_overrides:
        env.update(env_overrides)

    ffmpeg_home = env.get("FFMPEG_HOME")
    if ffmpeg_home:
        env["PATH"] = prepend_path_entry(f"{ffmpeg_home}/bin", env.get("PATH", ""))
    conda_lib_path = env.get("CONDA_LIB_PATH")
    ordered_libs = [path for path in (f"{ffmpeg_home}/lib" if ffmpeg_home else None, conda_lib_path) if path]
    env["LD_LIBRARY_PATH"] = prepend_path_entries(ordered_libs, env.get("LD_LIBRARY_PATH", ""))
    env["KAI0_ROOT"] = str(PROJECT_ROOT)
    env["TASK_A_ROOT"] = str(PROJECT_ROOT / "datasets" / "xiaoyu_Task_A")
    env["PYTHONPATH"] = prepend_path_entry(str(source / "src"), env.get("PYTHONPATH", ""))

    if env.get("DEBUG") == "1":
        env.setdefault("OPENPI_DEBUG_TRAIN", "1")
        env.setdefault("OPENPI_DEBUG_INTERVAL", "1")
        env.setdefault("OPENPI_DEBUG_SAMPLE_INTERVAL", "64")
        env.setdefault("OPENPI_DEBUG_SLOW_MS", "500")
    return env
