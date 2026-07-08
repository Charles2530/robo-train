"""Lightweight training debug timings. Enable with OPENPI_DEBUG_TRAIN=1."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Any

_log = logging.getLogger("openpi.debug")

_tls = threading.local()
_last_batch: dict[str, float | int] = {}


def enabled() -> bool:
    return os.environ.get("OPENPI_DEBUG_TRAIN", "").lower() in ("1", "true", "yes")


def interval() -> int:
    try:
        return max(1, int(os.environ.get("OPENPI_DEBUG_INTERVAL", "1")))
    except ValueError:
        return 1


def sample_interval() -> int:
    try:
        return max(1, int(os.environ.get("OPENPI_DEBUG_SAMPLE_INTERVAL", "64")))
    except ValueError:
        return 64


def slow_threshold_ms() -> float:
    try:
        return max(1.0, float(os.environ.get("OPENPI_DEBUG_SLOW_MS", "500")))
    except ValueError:
        return 500.0


def should_log_every(n: int) -> bool:
    return n % interval() == 0


def should_log_slow(ms: float, n: int) -> bool:
    return should_log_every(n) or ms >= slow_threshold_ms()


def reset_batch_timing() -> None:
    _last_batch.clear()


def set_batch_timing(**fields: float | int) -> None:
    _last_batch.update(fields)


def get_batch_timing() -> dict[str, float | int]:
    return dict(_last_batch)


def bottleneck_tag(train_ms: float, fetch_ms: float, *, step: int) -> str:
    if step == 0 and train_ms >= 10_000:
        return "compile"
    if fetch_ms >= slow_threshold_ms():
        return "data_wait"
    if train_ms >= slow_threshold_ms() and fetch_ms < train_ms * 0.2:
        return "compute"
    return "ok"


def log_fetch(n: int, *, wait: float, shard: float, parse: float) -> None:
    tot = wait + shard + parse
    if not should_log_slow(tot, n):
        return
    log(
        "fetch",
        n=n,
        wait=f"{wait:.0f}ms",
        shard=f"{shard:.0f}ms",
        parse=f"{parse:.0f}ms",
        tot=f"{tot:.0f}ms",
    )


def log_step(*, step: int, train_ms: float, fetch_ms: float) -> None:
    timing = get_batch_timing()
    bt = bottleneck_tag(train_ms, fetch_ms, step=step)
    fields: dict[str, Any] = {
        "s": step,
        "train": f"{train_ms:.0f}ms",
        "fetch": f"{fetch_ms:.0f}ms",
        "bt": bt,
    }
    for key in ("wait", "shard", "parse"):
        if key in timing:
            fields[key] = f"{float(timing[key]):.0f}ms"
    if not should_log_slow(fetch_ms, step) and not should_log_every(step):
        return
    log("step", **fields)


def log_phase(name: str, *, ms: float | None = None) -> None:
    if ms is None:
        log("phase", name=name)
    else:
        log("phase", name=name, ms=f"{ms:.0f}ms")


def _emit(msg: str) -> None:
    # Short single-line logs; flush immediately, avoid tqdm interference.
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def log(tag: str, **fields: Any) -> None:
    if not enabled():
        return
    parts = " ".join(f"{k}={v}" for k, v in fields.items())
    _emit(f"DBG {tag} {parts}")


def patch_lerobot_dataset() -> None:
    """Instrument LeRobot __getitem__ in DataLoader worker processes."""
    if not enabled():
        return
    import lerobot.common.datasets.lerobot_dataset as ld

    cls = ld.LeRobotDataset
    if getattr(cls.__getitem__, "_openpi_debug_patched", False):
        return

    orig_getitem = cls.__getitem__
    orig_query_hf = cls._query_hf_dataset
    orig_query_vid = cls._query_videos

    def timed_query_hf(self, query_indices):
        t0 = time.perf_counter()
        out = orig_query_hf(self, query_indices)
        _tls.hf_ms = (time.perf_counter() - t0) * 1000
        return out

    def timed_query_vid(self, query_timestamps, ep_idx):
        t0 = time.perf_counter()
        out = orig_query_vid(self, query_timestamps, ep_idx)
        _tls.vid_ms = (time.perf_counter() - t0) * 1000
        return out

    counter = {"n": 0}

    def timed_getitem(self, idx):
        _tls.hf_ms = 0.0
        _tls.vid_ms = 0.0
        t0 = time.perf_counter()
        out = orig_getitem(self, idx)
        tot_ms = (time.perf_counter() - t0) * 1000
        counter["n"] += 1
        n = counter["n"]
        if n % sample_interval() == 0 or tot_ms >= slow_threshold_ms():
            wid = getattr(_tls, "worker_id", "?")
            st = "slow" if tot_ms >= slow_threshold_ms() else "ok"
            log(
                "sample",
                w=wid,
                i=idx,
                hf=f"{_tls.hf_ms:.0f}ms",
                vid=f"{_tls.vid_ms:.0f}ms",
                tot=f"{tot_ms:.0f}ms",
                st=st,
            )
        return out

    cls._query_hf_dataset = timed_query_hf
    cls._query_videos = timed_query_vid
    cls.__getitem__ = timed_getitem
    cls.__getitem__._openpi_debug_patched = True  # type: ignore[attr-defined]
    _log.info("LeRobot debug timing patched (sample_interval=%d)", sample_interval())


class _DebugDatasetWrap:
    """Module-level wrapper so PyTorch DataLoader workers can pickle the dataset."""

    _openpi_debug_wrapped = True

    def __init__(self, inner: Any):
        self._inner = inner
        self._n = 0

    def __getitem__(self, idx):
        t0 = time.perf_counter()
        out = self._inner[idx]
        ms = (time.perf_counter() - t0) * 1000
        self._n += 1
        if self._n % sample_interval() == 0 or ms >= slow_threshold_ms():
            st = "slow" if ms >= slow_threshold_ms() else "ok"
            log("transform", i=idx, ms=f"{ms:.0f}ms", st=st)
        return out

    def __len__(self):
        return len(self._inner)

    def __getattr__(self, name):
        # Use object.__getattribute__ to avoid re-entering __getattr__ when
        # _inner itself hasn't been set yet (e.g. during unpickling).
        try:
            inner = object.__getattribute__(self, "_inner")
        except AttributeError:
            raise AttributeError(name)
        return getattr(inner, name)


def wrap_dataset(dataset: Any) -> Any:
    """Wrap top-level dataset __getitem__ for transform overhead (main path)."""
    if not enabled():
        return dataset
    if getattr(dataset, "_openpi_debug_wrapped", False):
        return dataset

    return _DebugDatasetWrap(dataset)
