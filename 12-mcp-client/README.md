# 12 MCP client
A real **MCP client** that speaks JSON-RPC over stdio to a live server subprocess:
it performs the `initialize` handshake, acknowledges `notifications/initialized`,
lists tools and invokes `tools/call`. 
Run: `python 12-mcp-client/main.py`
