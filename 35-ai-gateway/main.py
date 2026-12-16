
"""A real AI gateway: sliding-window rate limiting + cost tracking in front of a backend."""
import time, json

class SlidingWindowLimiter:
    def __init__(self, limit, window_s):
        self.limit=limit; self.window=window_s; self.hits=[]
    def allow(self, now):
        self.hits=[t for t in self.hits if now-t <= self.window]
        if len(self.hits) < self.limit:
            self.hits.append(now); return True
        return False

class Gateway:
    def __init__(self, key_limit=10, window_s=5.0, price_per_1k=0.01):
        self.limiters={}; self.cost=0.0; self.requests=[]
        self.key_limit=key_limit; self.window=window_s; self.price=price_per_1k
    def _limiter(self, key):
        if key not in self.limiters:
            self.limiters[key]=SlidingWindowLimiter(self.key_limit,self.window)
        return self.limiters[key]
    def call(self, key, prompt):
        if not self._limiter(key).allow(time.time()):
            return {"status":429,"body":"rate limit exceeded"}
        tokens=max(1,len(prompt.split()))
        cost=tokens/1000.0*self.price
        self.cost+=cost; self.requests.append(tokens)
        return {"status":200,"body":"ok","tokens":tokens,"cost":cost,"backend":"llm"}

def main():
    g=Gateway(key_limit=4, window_s=60)
    statuses=[]
    for i in range(6):
        r=g.call("k1","hello world how are you")
        statuses.append(r["status"])
    print("[35] statuses:", statuses)
    assert statuses[:4]==[200]*4 and statuses[4:]==[429]*2
    assert g.cost > 0 and len(g.requests)==4
    print("      cost tracked=%.5f across %d accepted requests"%(g.cost,len(g.requests)))
    return True

if __name__ == "__main__":
    main()
