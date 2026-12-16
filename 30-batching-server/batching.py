import time, heapq

class Request:
    def __init__(self, rid, prompt, max_tokens): self.rid, self.prompt, self.max = rid, prompt, max_tokens

class ContinuousBatching:
    def __init__(self, model, max_batch=4):
        self.model = model; self.max_batch = max_batch; self.active = []
    def submit(self, req): self.active.append(req)
    def step(self):
        # greedy schedule: fill until max_batch
        batch, remaining = [], []
        for r in self.active:
            if len(batch) < self.max_batch: batch.append(r)
            else: remaining.append(r)
        self.active = remaining
        for r in batch:
            r.prompt = self.model.generate(r.prompt, 1)
        return batch

class DummyModel:
    def generate(self, prompt, n): return prompt + "."
if __name__ == "__main__":
    s = ContinuousBatching(DummyModel())
    for i in range(6): s.submit(Request(i, "x", 10))
    done = s.step(); print("batched", len(done), "of 6; queued", len(s.active))
