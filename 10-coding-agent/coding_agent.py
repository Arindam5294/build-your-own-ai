import subprocess, tempfile, os

class CodingAgent:
    def __init__(self, run_tool="local"):
        self.run_tool = run_tool
    def write_and_run(self, code, language="python"):
        if self.run_tool == "local":
            with tempfile.NamedTemporaryFile(suffix="."+language, delete=False, mode="w") as f:
                f.write(code); path = f.name
            try:
                out = subprocess.run(["python", path], capture_output=True, text=True, timeout=10)
                return out.stdout, out.stderr
            except subprocess.TimeoutExpired:
                return "", "TIMEOUT"

if __name__ == "__main__":
    agent = CodingAgent()
    out, err = agent.write_and_run("print('hello from agent-driven code')")
    print("stdout:", out, "stderr:", err)
