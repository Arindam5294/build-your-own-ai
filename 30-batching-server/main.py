
"""Dynamic batching server: a request queue grouped into batches and processed."""
import numpy as np, time, heapq

class BatchedServer:
    def __init__(self, max_batch=8, flush_ms=15, seed=0):
        self.max_batch=max_batch; self.flush_interval=flush_ms/1000.0
        self.rng=np.random.default_rng(seed)
        self.W=self.rng.normal(0,1,8)
        self.queue=[]; self.next_id=0; self.results={}
        self.stats={"batches":0,"requests":0}
    def predict_one(self,x): return float(np.dot(x,self.W))
    def arrival(self, t):
        # returns (arrival, id, vector)
        x=self.rng.normal(0,1,8)
        self.next_id+=1
        self.queue.append([t, self.next_id, x])
        if len(self.queue)>=self.max_batch: self.flush(t)
        return self.next_id
    def flush(self, t):
        if not self.queue: return
        batch=self.queue[:]; self.queue.clear()
        self.stats["batches"]+=1; self.stats["requests"]+=len(batch)
        # process batch
        X=np.array([b[2] for b in batch])
        Y=X@self.W
        for (at,iid,x),y in zip(batch,Y):
            self.results[iid]=(y, t-at)   # (value, latency)
    def run(self, arrivals):
        for t in arrivals:
            self.arrival(t)
        self.flush(arrivals[-1]+ self.flush_interval)   # final flush
        return self.results

def main():
    rng=np.random.default_rng(0)
    arrivals=np.sort(rng.uniform(0,1,120))
    srv=BatchedServer(max_batch=8, flush_ms=15)
    results=srv.run(arrivals)
    latencies=[lat for _,lat in results.values()]
    print("[30] requests served=%d batches=%d avg_latency=%.1f ms max_batch=%d"%(
        len(results), srv.stats["batches"], np.mean(latencies)*1000, 8))
    assert len(results)==120   # every request answered
    assert np.mean(latencies) < 0.05
    assert srv.stats["batches"] < 40   # batching collapsed many into few
    return True

if __name__ == "__main__":
    main()
