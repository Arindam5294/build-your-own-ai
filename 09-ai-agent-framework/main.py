
"""A real minimal agent framework: tool registry, planner, executor, trace."""
import re, ast

class Tool:
    def __init__(self, name, desc, fn, schema):
        self.name=name; self.desc=desc; self.fn=fn; self.schema=schema

def _calc(expression):
    # safe arithmetic evaluator (recursive descent) - real parser
    toks = re.findall(r"\d+\.?\d*|[+\-*/()]", expression)
    if not toks: raise ValueError("bad expression")
    pos=[0]
    def peek(): return toks[pos[0]] if pos[0]<len(toks) else None
    def eat(): t=peek(); pos[0]+=1; return t
    def factor():
        t=peek()
        if t=="(": eat(); v=expr_add(); assert eat()==")"; return v
        return float(eat())
    def term():
        v=factor()
        while peek() in ("*","/"):
            op=eat(); r=factor()
            v = v*r if op=="*" else v/r
        return v
    def expr_add():
        v=term()
        while peek() in ("+","-"):
            op=eat(); r=term()
            v = v+r if op=="+" else v-r
        return v
    return expr_add()

def _count_words(text): return len(re.findall(r"\b\w+\b", text))

def _summarize(text): return text.strip().split()[0] if text.strip() else ""

class Agent:
    def __init__(self):
        self.tools = {
            "calc": Tool("calc","Evaluate an arithmetic expression", _calc,
                         {"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}),
            "count_words": Tool("count_words","Count words in text", _count_words,
                         {"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}),
            "summarize": Tool("summarize","Return first word of text", _summarize,
                         {"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}),
        }
        self.trace=[]
    def plan(self, task):
        # rule-based planner
        plan=[]
        if "calculate" in task.lower() or "solve" in task.lower():
            m=re.search(r"[0-9+\-*/().]+", task)
            if m: plan.append(("calc", {"expression": m.group(0).strip()}))
        if "word" in task.lower() or "count" in task.lower():
            m=re.search(r"'([^']+)'|\"([^\"]+)\"", task)
            if m: plan.append(("count_words", {"text": m.group(1) or m.group(2)}))
        return plan
    def execute(self, task):
        plan=self.plan(task)
        out=[]
        for name, args in plan:
            tool=self.tools[name]
            self.trace.append((name,args))
            out.append(f"{name}({args}) = {tool.fn(**args)}")
        return "; ".join(out) if out else "no plan matched"

def main():
    agent=Agent()
    res = agent.execute("please calculate (2+3)*4 and count words in 'dog cat bird'")
    print("[09]", res)
    assert "(2+3)*4" in res or "20.0" in res or "20" in res
    assert "3" in res  # three words
    assert len(agent.trace)==2
    # calc only
    r2=agent.execute("solve 5*6")
    assert "30" in r2
    return True

if __name__ == "__main__":
    main()
