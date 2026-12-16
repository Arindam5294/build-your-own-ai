import json, time, numpy as np

class Memory:
    def __init__(self):
        self.episodic = []   # (timestamp, summary, emb)
        self.semantic = {}   # facts
    def remember(self, summary, emb=None):
        self.episodic.append((time.time(), summary, emb))
    def record_fact(self, key, value):
        self.semantic[key] = value
    def recall_semantic(self, key): return self.semantic.get(key)
    def recall_recent(self, n=3):
        return [e[1] for e in self.episodic[-n:]]
    def recall_similar(self, q_emb, k=2):
        sims = []
        for ts, s, e in self.episodic:
            if e is not None:
                sims.append((np.dot(q_emb, e), s))
        sims.sort(reverse=True)
        return [s for _, s in sims[:k]]

if __name__ == "__main__":
    m = Memory()
    m.remember("user likes Python", [1, 0, 0])
    m.remember("building a Web3 agent", [0, 1, 0])
    m.record_fact("preferred_lang", "python")
    print("recent:", m.recall_recent())
    print("fact:", m.recall_semantic("preferred_lang"))
    print("similar:", m.recall_similar([0.9, 0.1, 0]))
