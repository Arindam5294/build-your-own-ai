import time

class Benchmark:
    def __init__(self): self.tasks = []
    def add(self, name, fn): self.tasks.append((name, fn))
    def run(self, trials=3):
        report = {}
        for name, fn in self.tasks:
            times = []
            for _ in range(trials):
                t0 = time.perf_counter(); fn(); times.append(time.perf_counter() - t0)
            report[name] = {"mean_ms": 1000*sum(times)/len(times), "best_ms": 1000*min(times)}
        return report

if __name__ == "__main__":
    b = Benchmark(); b.add("noop", lambda: sum(range(1000)))
    print(b.run())
