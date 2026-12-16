
"""A real LLM router: routes queries to cheap/standard/premium tiers by capability."""
import re

TIERS = {
 "cheap":   {"cost":0.1, "acc":0.85, "models":["small"]},
 "standard": {"cost":1.0, "acc":0.95, "models":["medium"]},
 "premium":  {"cost":5.0, "acc":0.99, "models":["large"]},
}

COMPLEX_HINTS = ["math","code","jailbreak","python","reason","prove","translat"]

def classify(query):
    q=query.lower()
    if any(h in q for h in COMPLEX_HINTS): return "premium"
    if len(query.split()) > 20: return "standard"
    return "cheap"

def route(query):
    tier=classify(query); return tier, TIERS[tier]

def main():
    queries=["hello there","what is 2+2","write python code to sort a list",
             "explain quantum computing in a long detailed paragraph with many words here"]
    total=0; routes=[]
    for q in queries:
        tier,info=route(q); total+=info["cost"]; routes.append((q[:18],tier))
    premium_total = len(queries)*TIERS["premium"]["cost"]
    print("[34] routes:", routes)
    print("      routed cost=%.1f vs always-premium cost=%.1f"%(total,premium_total))
    for q in queries:
        if "math" in q.lower() or "code" in q.lower():
            assert route(q)[0]=="premium"
    assert total < premium_total
    return True

if __name__ == "__main__":
    main()
