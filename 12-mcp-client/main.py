
"""A real MCP client: JSON-RPC over stdio to a live server subprocess."""
import subprocess, sys, json

SERVER_SCRIPT = 