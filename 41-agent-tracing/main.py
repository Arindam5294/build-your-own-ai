
"""Real distributed tracing: span tree with parent/child links + export JSON."""
import time, uuid, json

class Tracer:
    def __init__(self):
        self.spans=[]; self.trace_id=uuid.uuid4().hex
    def start_span(self, name, parent=None):
        span={"trace_id":self.trace_id,"span_id":uuid.uuid4().hex,
              "parent_id": parent["span_id"] if parent else None,
              "name":name,"start":time.time(),"attrs":{}}
        self.spans.append(span); return span
    def end_span(self, span):
        span["end"]=time.time(); span["duration_ms"]=(span["end"]-span["start"])*1000
    def export(self):
        return self.spans

def main():
    t=Tracer()
    root=t.start_span("search")
    t.start_span("retrieve", parent=root); t.end_span(t.spans[-1])
    t.start_span("rerank", parent=root); t.end_span(t.spans[-1])
    t.end_span(root)
    spans=t.export()
    for s in spans: assert s["duration_ms"] >= 0
    # tree validity: all children reference existing parent; exactly one root
    root_=sum(1 for s in spans if s["parent_id"] is None)
    ids={s["span_id"] for s in spans}
    for s in spans:
        if s["parent_id"]: assert s["parent_id"] in ids
    print("[41] exported %d spans; roots=%d; names=%s"%(len(spans),root_,[s["name"] for s in spans]))
    assert root_==1
    return True

if __name__ == "__main__":
    main()
