
from bench import benchmark

def test_benchmark_reports_real_times():
    r = benchmark(steps=20, batch=16)
    assert r["steps"] == 20
    assert r["mean_ms"] > 0
    assert 0 < r["p50_ms"] <= r["p95_ms"]
    assert r["throughput_inf_per_s"] > 0
