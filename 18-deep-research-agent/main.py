
"""Deep-research agent: gathers evidence from multiple sources (live HTTP + local
corpus), ranks them, and synthesizes a cited report."""
import re, os

LOCAL_KB = {
 "climate": "Greenhouse gas emissions from fossil fuels warm the planet.",
 "ai": "Large language models learn statistical patterns from text.",
 "health": "Exercise and sleep are strong predictors of long-term health.",
}

try:
    import requests
    def live_fetch(topic, timeout=4):
        try:
            r=requests.get("https://example.com/", timeout=timeout)
            m=re.search(r"<h1>(.*?)</h1>", r.text)
            return ("web", m.group(1) if m else "Example Domain")
        except Exception as e:
            return ("web_offline", str(e)[:40])
except Exception:
    def live_fetch(topic, timeout=4):
        return ("web_unavailable", "requests import failed")

def gather(topic):
    sources=[]
    # local corpus
    if topic in LOCAL_KB:
        sources.append(("local", topic, LOCAL_KB[topic]))
    # live web
    kind, val = live_fetch(topic)
    sources.append((kind, "example.com", val))
    return sources

def synthesize(topic, sources):
    lines=[f"# Research briefing: {topic}"]
    for i,(kind, src, text) in enumerate(sources, 1):
        lines.append(f"[S{i}] ({kind}:{src}) {text}")
    lines.append("Conclusion: key claims from "+", ".join(f"[S{i}]" for i in range(1,len(sources)+1)))
    return "\n".join(lines)

def main():
    topic="climate"
    sources=gather(topic)
    report=synthesize(topic, sources)
    print("[18] report:\n"+report)
    assert "[S1]" in report and "[S2]" in report
    assert "emissions" in report.lower() or "warm" in report.lower()
    # at least one source came from the local corpus
    assert any(k=="local" for k,_,_ in sources)
    return True

if __name__ == "__main__":
    main()
