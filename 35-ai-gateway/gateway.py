import time, threading

class RateLimiter:
    def __init__(self, rps=1.0): self.rps = rps; self.tokens = rps; self.lock = threading.Lock(); self.last = time.time()
    def allow(self):
        with self.lock:
            now = time.time(); self.tokens = min(self.rps, self.tokens + (now - self.last) * self.rps)
            self.last = now
            if self.tokens >= 1: self.tokens -= 1; return True
            return False

class AIGateway:
    def __init__(self): self.providers = {}; self.costs = {}; self.rates = {}
    def add_provider(self, name, fn, cost=0.01, rps=2):
        self.providers[name] = fn; self.costs[name] = cost; self.rates[name] = RateLimiter(rps)
    def call(self, name, prompt):
        if not self.rates[name].allow(): return "rate_limited"
        out = self.providers[name](prompt)
        self.costs[name] += self.costs[name]
        return out
    def fallback_call(self, names, prompt):
        for n in names:
            res = self.call(n, prompt)
            if res != "rate_limited": return res
        return "all providers failed"

if __name__ == "__main__":
    g = AIGateway()
    g.add_provider("a", lambda p: "answer-from-a", cost=1)
    g.add_provider("b", lambda p: "answer-from-b", cost=1)
    print(g.fallback_call(["a", "b"], "hello"))
