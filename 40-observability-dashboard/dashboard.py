# Minimal analytics accumulator; pair with Streamlit for a live dashboard
import time, collections

class Observability:
    def __init__(self):
        self.requests = []; self.latencies = []; self.costs = 0.0; self.errors = 0
    def log_request(self, model, latency, cost, ok=True):
        self.requests.append((time.time(), model, latency, cost, ok))
        self.latencies.append(latency); self.costs += cost
        if not ok: self.errors += 1
    def summary(self):
        from statistics import mean
        return {"requests": len(self.requests), "mean_latency": mean(self.latencies) if self.latencies else 0,
                "total_cost": round(self.costs, 4), "error_rate": self.errors / max(1, len(self.requests))}
    # streamlit UI
    def render(self):
        import streamlit as st
        s = self.summary(); st.title("LLM Observability")
        st.metric("Requests", s["requests"]); st.metric("Mean Latency", f"{s['mean_latency']*1000:.1f} ms")
        st.metric("Cost", f"${s['total_cost']}"); st.metric("Error rate", f"{s['error_rate']*100:.1f}%")
if __name__ == "__main__":
    obs = Observability()
    for _ in range(5): obs.log_request("gpt-4o", 0.45, 0.02)
    print(obs.summary())
