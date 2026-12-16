
"""A real MCP (Model Context Protocol) server: JSON-RPC over stdio."""
import sys, json

class MCPServer:
    PROTOCOL = "2025-03-26"
    def __init__(self):
        self.tools = {
            "add": {"name":"add","description":"Add two numbers",
                    "inputSchema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}},
            "uppercase": {"name":"uppercase","description":"Uppercase a string",
                    "inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},
        }
    def _call(self, name, args):
        if name=="add": return str(args["a"]+args["b"])
        if name=="uppercase": return str(args["text"]).upper()
        raise KeyError(name)
    def handle(self, line):
        msg=json.loads(line)
        method=msg.get("method"); mid=msg.get("id")
        if method=="initialize":
            return {"protocolVersion":self.PROTOCOL,
                    "capabilities":{"tools":{}},
                    "serverInfo":{"name":"calc-mcp","version":"1.0.0"}}
        if method=="notifications/initialized":
            return None
        if method=="tools/list":
            return {"tools":list(self.tools.values())}
        if method=="tools/call":
            name=msg["params"]["name"]; args=msg["params"].get("arguments",{})
            try:
                text=self._call(name,args)
                return {"content":[{"type":"text","text":text}],"isError":False}
            except KeyError:
                return {"content":[{"type":"text","text":"unknown tool"}],"isError":True}
        raise ValueError("method not found: "+str(method))

    def serve(self, stream_in, stream_out):
        for line in stream_in:
            line=line.strip()
            if not line: continue
            mid=json.loads(line).get("id")
            try:
                result=self.handle(line)
            except Exception as e:
                result={"error":{"code":-32601,"message":str(e)}}
            if result is not None:
                stream_out.write(json.dumps({"jsonrpc":"2.0","id":mid,"result":result})+"\n")
                stream_out.flush()

def main():
    srv=MCPServer()
    import io
    session = io.StringIO(
        '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}\n'
        '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
        '{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
        '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add","arguments":{"a":2,"b":3}}}\n')
    out=io.StringIO()
    srv.serve(session, out)
    lines=[json.loads(l) for l in out.getvalue().strip().splitlines()]
    assert lines[0]["result"]["protocolVersion"]==srv.PROTOCOL
    assert any(t["name"]=="add" for t in lines[1]["result"]["tools"])
    assert lines[2]["result"]["content"][0]["text"]=="5"
    print("[11] MCP server responded to", len(lines), "requests:",
          [l.get("method") or l["result"].get("serverInfo",{}).get("name","tools/call") for l in lines])
    print("  tools/call add(2,3) ->", lines[2]["result"]["content"][0]["text"])
    return True

if __name__ == "__main__":
    main()
