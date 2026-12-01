"""Task-agnostic harness for compressing and gating on-device ONNX models."""
from .criteria import Criteria, evaluate, select_best
from .runner import run
from .tasks import ClassificationTask, Task, load_task

__all__ = ["Criteria", "evaluate", "select_best", "run",
           "ClassificationTask", "Task", "load_task"]
