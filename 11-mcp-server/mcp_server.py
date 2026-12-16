import json, sys

# Minimal Model Context Protocol (MCP) server over stdio JSON lines.
class MCPTool:
    def __init__(self, name, handler, description=""):
        self.name = name; self.handler = handler; self.description = description

class MCPServer:
    def __init__(self):
        self.tools = {}
    def register(self, tool):
        self.tools[tool.name] = tool
    def _handle(self, rpc):
        if rpc.get("method") == "tools/list":
            return {"tools": [{"name": t.name, "description": t.description} for t in self.tools.values()]}
        if rpc.get("method") == "tools/call":
            name = rpc["params"]["name"]; args = rpc["params"].get("arguments", {})
            if name in self.tools:
                result = self.tools[name].handler(**args)
                return {"content": [{"type": "text", "text": str(result)}]}
            return {"error": "tool not found"}
        return {"error": "unknown method"}
    def serve_stdio(self):
        for line in sys.stdin:
            rpc = json.loads(line)
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rpc.get("id"), "result": self._handle(rpc)}) + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    srv = MCPServer()
    srv.register(MCPTool("echo", lambda text: text, "echo text"))
    srv.register(MCPTool("add", lambda a, b: a + b, "add numbers"))
    # demo: call directly
    print(srv._handle({"method": "tools/list"}))
