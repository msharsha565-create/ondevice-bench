"""Export a self-contained bundle (eval set + model variants) for the on-device runner.

Layout written to out_dir:
  manifest.json              what the device needs to know
  models/<variant>.onnx      one file per compression variant (fp32 always included)
  samples/sNNNNN_<input>.bin float32 little-endian input tensors, one per sample

Scope: single-input models with float32 inputs and top-1 classification scoring.
Other input types or metrics need the device scorer extended (see device/core).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .runner import DEFAULT_VARIANTS
from .tasks import load_task
from .variants import make_variant

SUPPORTED_METRIC = "top1_accuracy"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def export_bundle(config: dict[str, Any], out_dir: str | Path,
                  max_samples: int | None = None) -> Path:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    (out / "samples").mkdir()

    task = load_task(config["task"])
    if task.metric_name != SUPPORTED_METRIC:
        raise ValueError(
            f"Device scorer supports {SUPPORTED_METRIC!r} only; task reports {task.metric_name!r}")

    variants = list(config.get("variants", DEFAULT_VARIANTS))
    if "fp32" not in variants:
        variants.insert(0, "fp32")
    options = config.get("variant_options", {})

    variant_entries = []
    work = out / "_work"
    for name in variants:
        artifact = make_variant(name, config["model"], work, task, options.get(name, {}))
        dst = out / "models" / f"{_safe(name)}.onnx"
        shutil.copyfile(artifact, dst)
        variant_entries.append({"name": name, "file": f"models/{dst.name}"})
    shutil.rmtree(work, ignore_errors=True)

    samples = []
    input_name = None
    input_shape = None
    for i, (feed, target) in enumerate(task.eval_samples()):
        if max_samples is not None and i >= max_samples:
            break
        if len(feed) != 1:
            raise ValueError("Bundle export supports single-input models only")
        (name, arr), = feed.items()
        arr = np.ascontiguousarray(arr, dtype="<f4")
        rel = f"samples/s{i:05d}_{_safe(name)}.bin"
        (out / rel).write_bytes(arr.tobytes())
        input_name, input_shape = name, list(arr.shape)
        samples.append({"file": rel, "label": int(target)})

    if not samples:
        raise ValueError("Task produced no eval samples")

    manifest = {
        "metric_name": task.metric_name,
        "input_name": input_name,
        "input_shape": input_shape,
        "output_index": int(getattr(task, "output_index", 0)),
        "samples": samples,
        "variants": variant_entries,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path
