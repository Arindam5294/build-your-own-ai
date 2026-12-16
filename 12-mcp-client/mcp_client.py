import json, subprocess, sys, tempfile, os

class MCPClient:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self._id = 0
    def _request(self, method, params):
        self._id += 1
        msg = json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        self.proc.stdin.write(msg + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line).get("result")
    def list_tools(self):
        return self._request("tools/list", {})
    def call_tool(self, name, **args):
        return self._request("tools/call", {"name": name, "arguments": args})

_SERVER_CODE = """
import sys, json
for line in sys.stdin:
    msg = json.loads(line)
    if msg["method"] == "tools/list":
        result = {"tools": [{"name": "echo", "description": "demo"}]}
    else:
        result = {"ok": True}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
"""

if __name__ == "__main__":
    tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
    tmp.write(_SERVER_CODE); tmp.close()
    c = MCPClient([sys.executable, tmp.name])
    print("tools:", c.list_tools())
    print("call:", c.call_tool("echo", x=1))
    os.unlink(tmp.name)
