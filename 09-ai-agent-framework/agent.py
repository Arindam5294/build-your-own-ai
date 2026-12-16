import re

def parse_args(argstr):
    argstr = argstr.strip()
    if not argstr:
        return {}
    args = {}
    for part in argstr.split(","):
        k, v = part.split("=", 1)
        k = k.strip(); v = v.strip()
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                v = v.strip("\"'")
        args[k] = v
    return args

class Agent:
    def __init__(self, name="agent"):
        self.name = name
        self.tools = {}
    def register_tool(self, name, fn, desc):
        self.tools[name] = (fn, desc)
    def act(self, fn, args):
        if fn in self.tools:
            return self.tools[fn][0](**args)
        return f"unknown tool: {fn}"
    def think_and_act(self, raw):
        m = re.search(r"call:\s*(\w+)\s*\(?(.*?)\)?", raw)
        if m:
            fn, argstr = m.group(1), m.group(2)
            args = parse_args(argstr)
            return self.act(fn, args)
        return "no action parsed"

def add(a, b):
    return a + b

if __name__ == "__main__":
    a = Agent()
    a.register_tool("add", add, "add two numbers")
    print(a.think_and_act("call: add(a=2, b=3)"))
