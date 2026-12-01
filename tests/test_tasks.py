import numpy as np
import pytest

from ondevice_bench.tasks import ClassificationTask, Task, load_task


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "d.npz"
    np.savez(path,
             inputs=np.zeros((4, 3), dtype=np.float32),
             labels=np.array([0, 1, 2, 1]),
             calib_inputs=np.ones((5, 3), dtype=np.float32))
    return str(path)


def test_classification_scores_argmax(dataset):
    t = ClassificationTask(dataset=dataset)
    assert t.score([np.array([[0.1, 0.9, 0.0]])], 1) == 1.0
    assert t.score([np.array([[0.1, 0.9, 0.0]])], 0) == 0.0


def test_eval_and_calibration_shapes(dataset):
    t = ClassificationTask(dataset=dataset, input_name="x")
    samples = list(t.eval_samples())
    assert len(samples) == 4
    feed, target = samples[0]
    assert set(feed) == {"x"} and feed["x"].shape == (1, 3) and target == 0
    assert len(t.calibration_feeds(3)) == 3


def test_missing_calib_warns(tmp_path):
    path = tmp_path / "nocal.npz"
    np.savez(path, inputs=np.zeros((2, 3)), labels=np.array([0, 1]))
    with pytest.warns(UserWarning, match="calib_inputs"):
        ClassificationTask(dataset=str(path))


class _MyAppTask(Task):
    metric_name = "custom"

    def eval_samples(self):
        yield {"x": np.zeros((1, 1), np.float32)}, 1

    def calibration_feeds(self, n):
        return [{"x": np.zeros((1, 1), np.float32)}]

    def score(self, outputs, target):
        return 1.0


def test_load_task_custom_module(dataset):
    t = load_task({"type": "test_tasks:_MyAppTask", "anything": 1})
    assert isinstance(t, _MyAppTask) and t.metric_name == "custom"


def test_load_task_unknown_type():
    with pytest.raises(ValueError):
        load_task({"type": "nope"})
