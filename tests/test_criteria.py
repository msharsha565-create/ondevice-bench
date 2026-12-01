from ondevice_bench.criteria import Criteria, evaluate, select_best


def _r(name, metric, size, lat=10.0, ram=None):
    return {"variant": name, "metric": metric, "size_mb": size,
            "latency_median_ms": lat, "ram_delta_mb": ram}


BASE = _r("fp32", 0.95, 10.0)


def test_passes_when_all_gates_hold():
    ok, reasons = evaluate(_r("int8", 0.94, 3.0), BASE, Criteria(max_metric_drop=0.02, max_size_mb=5))
    assert ok and reasons == []


def test_accuracy_drop_gate():
    ok, reasons = evaluate(_r("int8", 0.80, 3.0), BASE, Criteria(max_metric_drop=0.02))
    assert not ok and any("metric drop" in r for r in reasons)


def test_size_and_latency_gates():
    c = Criteria(max_metric_drop=0.5, max_size_mb=2.0, max_latency_ms=5.0)
    ok, reasons = evaluate(_r("x", 0.95, 3.0, lat=8.0), BASE, c)
    assert not ok
    assert any("size" in r for r in reasons) and any("latency" in r for r in reasons)


def test_unknown_ram_is_not_a_failure():
    c = Criteria(max_metric_drop=0.5, max_ram_delta_mb=1.0)
    ok, _ = evaluate(_r("x", 0.95, 3.0, ram=None), BASE, c)
    assert ok


def test_select_best_prefers_smallest_passing():
    results = [
        dict(_r("a", 0.94, 3.0), passed=True),
        dict(_r("b", 0.93, 2.0), passed=True),
        dict(_r("c", 0.99, 1.0), passed=False),
    ]
    assert select_best(results)["variant"] == "b"


def test_select_best_breaks_size_ties_by_accuracy():
    results = [
        dict(_r("a", 0.90, 2.0), passed=True),
        dict(_r("b", 0.93, 2.0), passed=True),
    ]
    assert select_best(results)["variant"] == "b"


def test_select_best_none_when_nothing_passes():
    assert select_best([dict(_r("a", 0.1, 1.0), passed=False)]) is None
