
import ast

class Issue:
    def __init__(self, line, severity, code, message):
        self.line, self.severity, self.code, self.message = line, severity, code, message
    def __repr__(self):
        return f"{self.code}@{self.line} [{self.severity}] {self.message}"

class CodeReviewer:
    """AST-based + pattern source reviewer for Python files."""

    CHECKS = ["unused-import", "undefined-name", "eval-use", "bare-except", "broad-except"]

    def review_source(self, source, filename="<string>"):
        findings = []
        tree = ast.parse(source)
        self._check_imports(tree, findings)
        self._check_undefined(tree, findings)
        self._check_eval(tree, findings)
        self._check_except(tree, findings)
        self._check_todo(source, findings)
        return findings

    def review_file(self, path):
        with open(path, encoding="utf-8") as f:
            return self.review_source(f.read(), path)

    def _check_imports(self, tree, findings):
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                pass
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    name = a.asname or a.name.split(".")[0]
                    if name not in used:
                        findings.append(Issue(node.lineno, "warning", "unused-import", f"unused import '{name}'"))
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name in ("*",):
                        continue
                    name = a.asname or a.name
                    if name not in used:
                        findings.append(Issue(node.lineno, "warning", "unused-import", f"unused import '{name}'"))

    def _check_undefined(self, tree, findings):
        # names that are loaded but never defined/parameterized in this module
        defined = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                defined.add(node.name)
                for a in getattr(node, "args", None).args if hasattr(node, "args") else []:
                    defined.add(a.arg)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        defined.add(t.id)
            elif isinstance(node, (ast.arg, ast.arguments)):
                pass
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in defined and not node.id.startswith("_"):
                    findings.append(Issue(node.lineno, "error", "undefined-name", f"'{node.id}' may be undefined"))

    def _check_eval(self, tree, findings):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                findings.append(Issue(node.lineno, "error", "eval-use", f"avoid {node.func.id}() (code injection risk)"))

    def _check_except(self, tree, findings):
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    findings.append(Issue(node.lineno, "error", "bare-except", "bare except: catches everything, add specific exception"))
                elif isinstance(node.type, ast.Tuple) and len(node.type.elts) > 2:
                    findings.append(Issue(node.lineno, "warning", "broad-except", "very broad except tuple"))

    def _check_todo(self, source, findings):
        for i, line in enumerate(source.splitlines(), 1):
            if "TODO" in line or "FIXME" in line:
                findings.append(Issue(i, "info", "todo", "TODO/FIXME comment present"))
