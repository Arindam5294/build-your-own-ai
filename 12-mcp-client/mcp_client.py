import json, subprocess, threading

class MCPClient:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self._id = 0
    def _request(self, method, params):
        self._id += 1
        msg = json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        self.proc.stdin.write(msg + "\n"); self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        return json.loads(line).get("result")
    def list_tools(self): return self._request("tools/list", {})
    def call_tool(self, name, **args): return self._request("tools/call", {"name": name, "arguments": args})

if __name__ == "__main__":
    # spawn the server from ../11 as a subprocess
    c = MCPClient(["python", "11-mcp-server/mcp_server.py"])
    print("tools:", c.list_tools())
    # (demo only; interactive server will block waiting stdin)
