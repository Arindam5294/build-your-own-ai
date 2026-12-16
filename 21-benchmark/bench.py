
import time
import statistics
import torch
import torch.nn as nn

class InferenceWorkload(nn.Module):
    """A small real model to benchmark inference on."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64))
    def forward(self, x):
        return self.net(x)

def benchmark(steps=50, batch=32):
    model = InferenceWorkload().eval()
    x = torch.randn(batch, 64)
    with torch.no_grad():
        for _ in range(5):
            model(x)  # warmup
        times = []
        for _ in range(steps):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    times = sorted(times)
    total = sum(times)
    p50 = statistics.median(times)
    p95 = times[int(0.95 * (len(times) - 1))]
    return {
        "steps": steps,
        "mean_ms": (total / steps) * 1000,
        "p50_ms": p50 * 1000,
        "p95_ms": p95 * 1000,
        "throughput_inf_per_s": steps / total,
        "samples_per_s": steps * batch / total,
    }
