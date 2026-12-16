import json, inspect

class ToolCallLayer:
    def __init__(self): self.registry = {}
    def register(self, name, fn, schema=None):
        self.registry[name] = {"fn": fn, "schema": schema or {}}
    def parse_tool_call(self, text):
        # LLM output -> structured call. Supports JSON or `name(args)`.
        text = text.strip()
        try:
            obj = json.loads(text)
            return obj.get("name"), obj.get("arguments", {})
        except Exception:
            pass
        if "(" in text:
            name, rest = text.split("(", 1)
            args = json.loads("{" + rest.rstrip(")") + "}")
            return name.strip(), args
        return None, None
    def invoke(self, text):
        name, args = self.parse_tool_call(text)
        if name in self.registry:
            return self.registry[name]["fn"](**args)
        return f"error: unknown tool {name}"

if __name__ == "__main__":
    lay = ToolCallLayer(); lay.register("multiply", lambda a, b: a * b)
    print(lay.invoke('{"name": "multiply", "arguments": {"a": 4, "b": 5}}'))
    print(lay.invoke("multiply(a=3, b=2)"))
