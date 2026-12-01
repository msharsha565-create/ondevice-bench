"""Compression variants: each takes a base ONNX model and writes a new one.

Built-in variants: fp32 (copy), int8_dynamic, int8_static.
Custom variants (pruning, distillation output, your own tooling) are plugged in
as "module:function" and called as fn(base_path, out_path, task, options) -> out_path.
"""
from __future__ import annotations

import importlib
import shutil
from pathlib import Path
from typing import Any, Callable

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

VariantFn = Callable[[str, str, Any, dict], str]
BUILTIN: dict[str, VariantFn] = {}


def register(name: str) -> Callable[[VariantFn], VariantFn]:
    def wrap(fn: VariantFn) -> VariantFn:
        BUILTIN[name] = fn
        return fn
    return wrap


class _FeedReader(CalibrationDataReader):
    def __init__(self, feeds: list[dict]) -> None:
        self._it = iter(feeds)

    def get_next(self):
        return next(self._it, None)


@register("fp32")
def _fp32(base: str, out: str, task: Any, options: dict) -> str:
    shutil.copyfile(base, out)
    return out


def _preprocess(base: str, out_dir: Path) -> str:
    """ORT's recommended graph cleanup (shape inference, op fusion) before quantizing."""
    prepped = out_dir / (Path(base).stem + ".prep.onnx")
    quant_pre_process(base, str(prepped), skip_symbolic_shape=True)
    return str(prepped)


@register("int8_dynamic")
def _int8_dynamic(base: str, out: str, task: Any, options: dict) -> str:
    # Weights quantized to int8 ahead of time; activations quantized at runtime.
    # Needs no calibration data. Helps MatMul/Gemm-heavy models most.
    prepped = _preprocess(base, Path(out).parent)
    quantize_dynamic(prepped, out, weight_type=QuantType.QInt8)
    return out


@register("int8_static")
def _int8_static(base: str, out: str, task: Any, options: dict) -> str:
    # Weights and activations quantized using representative inputs.
    # Usually the most accurate int8 option for convolutional models.
    feeds = task.calibration_feeds(int(options.get("calib_samples", 64)))
    prepped = _preprocess(base, Path(out).parent)
    quantize_static(
        prepped, out, _FeedReader(feeds),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )
    return out


def _load_plugin(spec: str) -> VariantFn:
    module_name, fn_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), fn_name)


def make_variant(name: str, base: str | Path, out_dir: str | Path, task: Any,
                 options: dict | None = None) -> Path:
    """Produce the artifact for one variant and return its path."""
    options = options or {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name.replace(':', '_').replace('.', '_')}.onnx"
    fn = BUILTIN[name] if name in BUILTIN else _load_plugin(name)
    result = fn(str(base), str(out), task, options)
    return Path(result)
