"""Example custom variant: magnitude pruning of weight initializers.

Plug it in from config as "variants": ["fp32", "demo_plugins:prune"] and set
"variant_options": {"demo_plugins:prune": {"sparsity": 0.3}}.

Note: pruning by zeroing weights shrinks the file only after the file is
compressed (zip). It is included to show the plugin interface; real speedups
need sparse kernels on the target runtime.
"""
from __future__ import annotations

import shutil

import numpy as np
import onnx
from onnx import numpy_helper


def prune(base: str, out: str, task, options: dict) -> str:
    sparsity = float(options.get("sparsity", 0.3))
    model = onnx.load(base)
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.ndim < 2 or arr.size == 0:
            continue  # leave biases and scalars alone
        threshold = np.quantile(np.abs(arr), sparsity)
        pruned = np.where(np.abs(arr) < threshold, 0.0, arr).astype(arr.dtype)
        init.CopyFrom(numpy_helper.from_array(pruned, name=init.name))
    onnx.save(model, out)
    return out
