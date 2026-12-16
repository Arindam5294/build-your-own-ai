
from parser import DocumentParser

HTML = """
<html><head><title>Doc</title></head><body>
<h1>Chapter One</h1><h2>Section</h2>
<p>First paragraph here.</p>
<p>Second paragraph.</p>
<table><tr><th>Name</th><th>Score</th></tr>
<tr><td>Alice</td><td>10</td></tr></table>
</body></html>"""

MD = "# Title\n\n## Subtitle\n\nSome body text.\n\n| City | Pop |\n|:---|---:|\n| Delhi | 30M |\n| Paris | 2M |\n\n```python\nx=1\n```\n\nTrailing para."

def test_parse_html_structure():
    r = DocumentParser.parse_html(HTML)
    assert r["title"] == "Doc"
    assert r["headings"][0] == {"level": 1, "text": "Chapter One"}
    assert len(r["paragraphs"]) == 2
    assert r["tables"][0][0] == ["Name", "Score"]
    assert r["tables"][0][1] == ["Alice", "10"]

def test_parse_markdown_structure():
    r = DocumentParser.parse_markdown(MD)
    assert r["headings"] == [{"level": 1, "text": "Title"}, {"level": 2, "text": "Subtitle"}]
    assert len(r["tables"]) == 1
    assert r["tables"][0][0] == ["City", "Pop"]
    assert r["tables"][0][1] == ["Delhi", "30M"]
    assert any("Some body text" in p for p in r["paragraphs"])
