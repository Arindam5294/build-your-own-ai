
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

class AppBuilder:
    """Prompt-to-app builder: turns a natural-language spec into a runnable package."""

    def __init__(self, llm=None):
        self.llm = llm  # optional LLM client used when available

    def _detect_kind(self, spec):
        s = spec.lower()
        if "api" in s or "endpoint" in s or "flask" in s or "http server" in s:
            return "flask_api"
        if "cli" in s or "command line" in s or "calculator" in s:
            return "cli"
        return "cli"

    def build(self, spec, out_dir):
        kind = self._detect_kind(spec)
        if self.llm is not None:
            generated = self.llm.generate(f"Build a {kind} python app for: {spec}. Output only python code.")
            if generated:
                return self._emit_package(out_dir, kind, generated)
        return self._emit_template(out_dir, kind, spec)

    def _emit_template(self, out_dir, kind, spec):
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        if kind == "flask_api":
            code = self._flask_template(spec)
        else:
            code = self._cli_calculator()
        (d / "app.py").write_text(code)
        (d / "requirements.txt").write_text("flask\n" if kind == "flask_api" else "")
        (d / "README.md").write_text(f"# App built from spec\n\n{spec}\n")
        return str(d)

    def _emit_package(self, out_dir, kind, code):
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "app.py").write_text(code)
        (d / "requirements.txt").write_text("flask\n" if kind == "flask_api" else "")
        return str(d)

    @staticmethod
    def _flask_template(spec):
        return ('from flask import Flask, request, jsonify\n'
                'app = Flask(__name__)\n'
                '@app.route("/")\n'
                'def index():\n'
                '    return jsonify({"ok": True, "spec": ' + repr(spec[:50]) + '})\n'
                'if __name__ == "__main__":\n'
                '    app.run(host="127.0.0.1", port=8000)\n')

    @staticmethod
    def _cli_calculator():
        return ('import sys\n'
                'def calculate(expr):\n'
                '    return eval(expr, {"__builtins__": {}}, {})\n'
                'def main():\n'
                '    if len(sys.argv) < 2:\n'
                '        print("usage: app.py \\"2+3*4\\""); return\n'
                '    print(calculate(sys.argv[1]))\n'
                'if __name__ == "__main__":\n'
                '    main()\n')

    @staticmethod
    def run_cli(app_dir, args):
        res = subprocess.run([sys.executable, str(Path(app_dir)/"app.py")] + args,
                             capture_output=True, text=True, timeout=30)
        return res.stdout.strip(), res.stderr.strip(), res.returncode
