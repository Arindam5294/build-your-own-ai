
from reviewer import CodeReviewer

CLEAN = "def add(a, b):\n    return a + b\n\nresult = add(1, 2)\n"
MESSY = ("import os\nimport math\n\n"
         "def f(x):\n"
         "    return eval('y')  # TODO fix this\n"
         "try:\n"
         "    x = f(1)\n"
         "except:\n"
         "    pass\n")

def test_clean_has_no_warnings():
    f = [i.code for i in CodeReviewer().review_source(CLEAN)]
    assert "unused-import" not in f
    assert "eval-use" not in f
    assert "bare-except" not in f

def test_messy_flags_issues():
    r = CodeReviewer().review_source(MESSY)
    codes = [i.code for i in r]
    assert "unused-import" in codes
    assert "eval-use" in codes
    assert "bare-except" in codes
    assert any(i.code == "todo" for i in r)
    assert any(i.code == "undefined-name" for i in r)
