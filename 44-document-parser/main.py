
"""Real document parser: HTML (bs4) + markdown/txt -> sections & chunks."""
import re

try:
    from bs4 import BeautifulSoup
    HAVE_BS4=True
except Exception:
    HAVE_BS4=False

def parse_html(html):
    soup=BeautifulSoup(html,"html.parser")
    sections=[]
    for h in soup.find_all(re.compile("^h[1-6]$")):
        title=h.get_text(strip=True)
        body=[]
        node=h.find_next_sibling()
        while node and node.name not in ("h1","h2","h3","h4","h5","h6"):
            if node.name in ("p","li","pre"):
                body.append(node.get_text(" ",strip=True))
            node=node.find_next_sibling()
        sections.append({"title":title,"body":" ".join(body)})
    return sections

def parse_md(md):
    sections=[]; cur=None
    for line in md.splitlines():
        m=re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if cur: sections.append(cur)
            cur={"title":m.group(2),"body":""}
        elif cur and line.strip():
            cur["body"] += " "+line.strip()
    if cur: sections.append(cur)
    return sections

def chunk_text(text, size=12):
    words=text.split(); return [" ".join(words[i:i+size]) for i in range(0,len(words),size)]

def main():
    html="<html><body><h1>Intro</h1><p>Welcome to our parser.</p><h2>Details</h2><p>It extracts sections nicely.</p></body></html>"
    sections=parse_html(html)
    print("[44] html sections ->", [(s["title"], s["body"][:24]) for s in sections])
    assert len(sections)==2 and sections[0]["title"]=="Intro"
    md="# Title\n\nSome text here.\n## Sub\nMore stuff."
    ms=parse_md(md)
    assert ms[0]["title"]=="Title" and ms[1]["title"]=="Sub"
    ch=chunk_text("one two three four five six seven eight", 3)
    assert ch==["one two three","four five six","seven eight"]
    print("      markdown sections:", len(ms), "| chunks:", ch)
    return True

if __name__ == "__main__":
    main()
