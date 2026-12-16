
import re
from bs4 import BeautifulSoup

class DocumentParser:
    """Structural parser for HTML and Markdown documents."""

    @staticmethod
    def parse_html(html):
        soup = BeautifulSoup(html, "html.parser")
        headings = []
        for h in soup.find_all(re.compile(r"^h[1-6]$")):
            headings.append({"level": int(h.name[1]), "text": h.get_text(strip=True)})
        paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if p.get_text(strip=True)]
        tables = []
        for table in soup.find_all("table"):
            rows = []
            for tr in table.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                if cells:
                    rows.append(cells)
            tables.append(rows)
        return {"headings": headings, "paragraphs": paragraphs, "tables": tables,
                "title": (soup.title.get_text(strip=True) if soup.title else None)}

    @staticmethod
    def parse_markdown(md):
        headings = []
        paragraphs = []
        tables = []
        current_table = None
        in_code = False
        for line in md.splitlines():
            if line.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            m = re.match(r"^(#{1,6})\s+(.*)$", line)
            if m:
                headings.append({"level": len(m.group(1)), "text": m.group(2).strip()})
                current_table = None
                continue
            if re.match(r"^\s*\|.*\|\s*$", line):
                if current_table is None:
                    current_table = []
                    tables.append(current_table)
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                # skip separator row (e.g. |---|---|)
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    current_table.append(cells)
                continue
            current_table = None
            if line.strip():
                paragraphs.append(line.strip())
        return {"headings": headings, "paragraphs": paragraphs, "tables": tables}
