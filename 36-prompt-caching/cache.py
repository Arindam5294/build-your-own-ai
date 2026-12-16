import hashlib

class PromptCache:
    def __init__(self): self.store = {}; self.hits = 0; self.misses = 0
    def _key(self, prompt): return hashlib.sha256(prompt.encode()).hexdigest()
    def get(self, prompt):
        k = self._key(prompt)
        if k in self.store: self.hits += 1; return self.store[k]
        self.misses += 1; return None
    def set(self, prompt, result): self.store[self._key(prompt)] = result
    def hit_rate(self): return self.hits / (self.hits + self.misses + 1e-9)

if __name__ == "__main__":
    c = PromptCache(); c.set("q1", "a1")
    print("hit:", c.get("q1"), "| miss:", c.get("q2"), "| hit rate:", round(c.hit_rate(), 2))
