"""Preprocessing and evaluation shared by the food demo.

preprocess() must match web/app.js: resize to size x size (no crop), scale to [0, 1],
then normalize per channel with the model's mean and std.
"""
from __future__ import annotations

import io
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image


def preprocess(image: bytes | Image.Image, size: int, mean, std) -> np.ndarray:
    img = Image.open(io.BytesIO(image)) if isinstance(image, (bytes, bytearray)) else image
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def read_rows(parquet_path: str | Path, limit: int | None = None, seed: int = 0):
    """Yield (image_bytes, label) from a Hugging Face image-classification parquet shard."""
    table = pq.read_table(parquet_path, columns=["image", "label"])
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    rows = [(im["bytes"], int(lb)) for im, lb in zip(images, labels)]
    if limit is not None and limit < len(rows):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[i] for i in sorted(idx)]
    return rows


def evaluate_model(model_path: str | Path, rows, size: int, mean, std,
                   latency_runs: int = 30, warmup: int = 3, threads: int = 1) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    correct = 0
    first = None
    for image, label in rows:
        x = preprocess(image, size, mean, std)
        if first is None:
            first = x
        out = sess.run(None, {name: x})[0].reshape(-1)
        correct += int(int(out.argmax()) == label)

    for _ in range(warmup):
        sess.run(None, {name: first})
    times = []
    for _ in range(latency_runs):
        t0 = time.perf_counter()
        sess.run(None, {name: first})
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p90 = times[min(len(times) - 1, int(round(0.9 * (len(times) - 1))))]

    return {
        "top1": correct / len(rows),
        "samples": len(rows),
        "latency_median_ms": statistics.median(times),
        "latency_p90_ms": p90,
        "host": f"{platform.system()} {platform.machine()}, ORT {ort.__version__}, 1 thread",
    }


def write_benchmark_json(out_path: str | Path, dataset: str, variants: list[dict]) -> None:
    """variants: [{"name", "file", "size_mb", **evaluate_model() output}]"""
    payload = {"dataset": dataset, "variants": variants}
    Path(out_path).write_text(json.dumps(payload, indent=2))
