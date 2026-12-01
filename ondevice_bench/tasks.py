"""Task plugins: anything that maps model inputs to a score.

A task supplies eval samples, calibration inputs, and a per-sample score.
Adding a new app (food photos, OCR, translation, speech, anything exported to
ONNX) means writing one class. The harness never looks at the task's domain.
"""
from __future__ import annotations

import importlib
import warnings
from typing import Any, Iterator

import numpy as np

Feed = dict[str, np.ndarray]


class Task:
    """Base class. Subclass and implement the three methods below."""

    metric_name = "score"

    def __init__(self, **options: Any) -> None:
        self.options = options

    def eval_samples(self) -> Iterator[tuple[Feed, Any]]:
        """Yield (model_feed, target) for every evaluation sample."""
        raise NotImplementedError

    def calibration_feeds(self, n: int) -> list[Feed]:
        """Return up to n representative model feeds used for static quantization."""
        raise NotImplementedError

    def score(self, outputs: list[np.ndarray], target: Any) -> float:
        """Per-sample score in [0, 1]; the harness averages it over the dataset."""
        raise NotImplementedError


class ClassificationTask(Task):
    """Single-label classification from an .npz file.

    The .npz must contain:
      inputs       (N, ...)  model inputs, one row per sample
      labels       (N,)      integer class ids
      calib_inputs (M, ...)  optional, inputs from the TRAIN split for calibration
    """

    metric_name = "top1_accuracy"

    def __init__(self, dataset: str, input_name: str = "input",
                 output_index: int = 0, **options: Any) -> None:
        super().__init__(**options)
        data = np.load(dataset)
        self.inputs = data["inputs"].astype(np.float32)
        self.labels = data["labels"].astype(np.int64)
        self.input_name = input_name
        self.output_index = output_index
        if "calib_inputs" in data.files:
            self.calib_inputs = data["calib_inputs"].astype(np.float32)
        else:
            self.calib_inputs = None
            warnings.warn(
                "Dataset has no calib_inputs; calibration will reuse eval inputs. "
                "Add a train-split calib_inputs array to avoid overstating accuracy.")

    def eval_samples(self) -> Iterator[tuple[Feed, Any]]:
        for x, y in zip(self.inputs, self.labels):
            yield {self.input_name: x[None]}, int(y)

    def calibration_feeds(self, n: int) -> list[Feed]:
        src = self.calib_inputs if self.calib_inputs is not None else self.inputs
        return [{self.input_name: x[None]} for x in src[:n]]

    def score(self, outputs: list[np.ndarray], target: Any) -> float:
        logits = np.asarray(outputs[self.output_index]).reshape(-1)
        return float(int(np.argmax(logits)) == int(target))


BUILTIN_TASKS = {"classification": ClassificationTask}


def load_task(spec: dict[str, Any]) -> Task:
    """Build a task from a config block.

    {"type": "classification", "dataset": "...npz", ...}      built-in
    {"type": "my_package.my_module:MyTask", ...}              your own app's task
    """
    spec = dict(spec)
    kind = spec.pop("type")
    if kind in BUILTIN_TASKS:
        cls = BUILTIN_TASKS[kind]
    elif ":" in kind:
        module_name, class_name = kind.split(":", 1)
        cls = getattr(importlib.import_module(module_name), class_name)
    else:
        raise ValueError(f"Unknown task type {kind!r}; use a built-in name or 'module:Class'")
    return cls(**spec)
