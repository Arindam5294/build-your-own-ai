import concurrent.futures

class WorkerAgent:
    def __init__(self, name, fn): self.name = name; self.fn = fn
    def run(self, task): return self.fn(task)

class Orchestrator:
    def __init__(self, workers): self.workers = workers
    def run(self, task, mode="parallel"):
        if mode == "parallel":
            with concurrent.futures.ThreadPoolExecutor() as ex:
                return {w.name: ex.submit(w.run, task).result() for w in self.workers}
        results = {}
        for w in self.workers: results[w.name] = w.run(task)
        return results

if __name__ == "__main__":
    w1 = WorkerAgent("summarizer", lambda t: f"summary of {t}")
    w2 = WorkerAgent("fact-checker", lambda t: f"checked {t}")
    orch = Orchestrator([w1, w2])
    print(orch.run("blockchain explainer"))
