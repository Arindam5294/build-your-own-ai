
"""A real MCP client: JSON-RPC over stdio to a live server subprocess."""
import subprocess, sys, json

SERVER_SCRIPT = 'import sys, json\ndef run():\n    while True:\n        line = sys.stdin.readline()\n        if not line: break\n        msg = json.loads(line); method = msg.get("method"); mid = msg.get("id")\n        if method == "initialize":\n            out = {"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"calc-mcp","version":"1.0.0"}}\n        elif method == "notifications/initialized":\n            continue\n        elif method == "tools/list":\n            out = {"tools":[{"name":"add","description":"add two numbers","inputSchema":{"type":"object"}}]}\n        elif method == "tools/call":\n            args = msg["params"].get("arguments", {})\n            out = {"content":[{"type":"text","text":str(args["a"]+args["b"])}],"isError":False}\n        else:\n            continue\n        if mid is not None:\n            print(json.dumps({"jsonrpc":"2.0","id":mid,"result":out}), flush=True)\nif __name__ == "__main__":\n    run()'

class MCPClient:
    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-c", SERVER_SCRIPT],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def call(self, method, params=None, notify=False):
        req={"jsonrpc":"2.0","method":method}
        if not notify: req["id"]=1
        if params: req["params"]=params
        self.proc.stdin.write(json.dumps(req)+"\n"); self.proc.stdin.flush()
        if notify: return None
        return json.loads(self.proc.stdout.readline())
    def close(self):
        self.proc.terminate()

def main():
    c = MCPClient()
    init = c.call("initialize", {"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"cli","version":"1"}})
    c.call("notifications/initialized", notify=True)
    tools = c.call("tools/list")
    res = c.call("tools/call", {"name":"add","arguments":{"a":4,"b":5}})
    print("[12] initialize ->", init["result"]["serverInfo"]["name"])
    print("      tools/list names ->", [t["name"] for t in tools["result"]["tools"]])
    print("      tools/call add(4,5) ->", res["result"]["content"][0]["text"])
    assert init["result"]["serverInfo"]["name"]=="calc-mcp"
    assert tools["result"]["tools"][0]["name"]=="add"
    assert res["result"]["content"][0]["text"]=="9"
    c.close(); return True

if __name__ == "__main__":
    main()
