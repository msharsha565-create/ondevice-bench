"""Measurements: model size, inference latency, and memory growth.

These run on the host CPU. Numbers from a laptop or CI box rank variants
correctly, but absolute latency and RAM must be re-measured on the target phone.
"""
from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import onnxruntime as ort


def size_mb(path: str | Path) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def rss_mb() -> float | None:
    """Resident memory of this process (Linux only). None where unavailable."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def make_session(path: str | Path, threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_ms(session: ort.InferenceSession, feed: dict, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        session.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p90 = times[min(len(times) - 1, int(round(0.9 * (len(times) - 1))))]
    return {
        "median_ms": statistics.median(times),
        "p90_ms": p90,
        "runs": runs,
    }
