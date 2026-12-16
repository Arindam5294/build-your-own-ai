import json, re

class Agent:
    def __init__(self, name="agent"):
        self.name = name; self.tools = {}
    def register_tool(self, name, fn, desc):
        self.tools[name] = (fn, desc)
    def act(self, fn, args):
        if fn in self.tools:
            return self.tools[fn][0](**args)
        return f"unknown tool: {fn}"
    def think_and_act(self, raw):
        # parse `call: tool(args)` style actions
        m = re.search(r"call:\s*(\w+)\s*\(?(.*?)\)?", raw)
        if m:
            fn, argstr = m.group(1), m.group(2)
            args = json.loads("{" + argstr + "}") if argstr else {}
            return self.act(fn, args)
        return "no action parsed"

def add(a, b): return a + b

if __name__ == "__main__":
    a = Agent(); a.register_tool("add", add, "add two numbers")
    print(a.think_and_act("call: add(a=2, b=3)"))
