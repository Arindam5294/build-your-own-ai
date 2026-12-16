# Simple rule-based code reviewer.
# Each rule: (label, predicate(line)).
RULES = [
    ("line too long", lambda l: len(l) > 88),
    ("missing docstring", lambda l: l.strip().startswith("def") and '"""' not in l),
    ("unused import hint", lambda l: l.strip().startswith("import") and "unused" in l),
]

class CodeReviewer:
    def review(self, code):
        issues = []
        for i, line in enumerate(code.splitlines(), 1):
            for label, cond in RULES:
                if cond(line):
                    issues.append((i, label))
        return issues

if __name__ == "__main__":
    code = "def f():\n" + "    " + "x" * 100 + "\n"
    print(CodeReviewer().review(code))
