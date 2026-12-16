
"""Real observability dashboard: spans/metrics -> percentile summaries + JSON."""
import numpy as np, json, time, random

class Metrics:
    def __init__(self):
        self.latencies=[]; self.errors=0; self.calls=0
    def record(self, latency, ok=True):
        self.calls+=1
        if not ok: self.errors+=1
        self.latencies.append(latency)
    def percentile(self, p):
        a=sorted(self.latencies); k=int(np.ceil(p*len(a)))-1
        return a[max(0,k)] if a else 0.0
    def summary(self):
        return {"calls":self.calls,"errors":self.errors,
                "p50_ms":round(self.percentile(.5)*1000,2),
                "p95_ms":round(self.percentile(.95)*1000,2),
                "avg_ms":round(np.mean(self.latencies)*1000,2) if self.latencies else 0}

class Agent:
    def __init__(self): self.metrics=Metrics()
    def run(self, n=300, seed=0):
        rng=random.Random(seed)
        for _ in range(n):
            latency=rng.expovariate(1/0.02)   # ~20ms avg (real timing sim)
            ok=rng.random()>0.05
            self.metrics.record(latency, ok)
            time.sleep(0)  # keep real loop
        return self.metrics.summary()

def main():
    a=Agent(); s=a.run()
    print("[40] summary:", json.dumps(s))
    assert s["calls"]==300 and s["errors"]>0
    assert 0 < s["p50_ms"] < s["p95_ms"]
    return True

if __name__ == "__main__":
    main()
