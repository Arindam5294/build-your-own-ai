import time, uuid

class Span:
    def __init__(self, name, parent=None):
        self.name, self.parent, self.id, self.children = name, parent, uuid.uuid4().hex[:8], []
        self.start = time.time()
        self.end = None
    def finish(self):
        self.end = time.time()
        return self
    def duration(self):
        return (self.end - self.start) if self.end else None

class Tracer:
    def __init__(self):
        self.spans = []
        self.active = []
    def start_span(self, name):
        parent = self.active[-1] if self.active else None
        s = Span(name, parent)
        if parent is not None:
            parent.children.append(s)
        self.active.append(s)
        return s
    def end_span(self, span):
        span.finish()
        self.spans.append(span)
        self.active.remove(span)
    def trace(self, name, fn):
        s = self.start_span(name)
        try:
            r = fn()
        finally:
            self.end_span(s)
        return r
    def report(self):
        return [{"name": s.name, "dur_ms": round((s.duration() or 0)*1000, 2),
                 "children": len(s.children)} for s in self.spans]

if __name__ == "__main__":
    t = Tracer()
    t.trace("agent", lambda: t.trace("tool_call", lambda: time.sleep(0.02)))
    print(t.report())
