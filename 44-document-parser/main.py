
from parser import DocumentParser

HTML = "<html><head><title>T</title></head><body><h1>Hello</h1><p>World</p><table><tr><th>A</th></tr></table></body></html>"
def main():
    p = DocumentParser()
    print(p.parse_html(HTML))
    print(p.parse_markdown("# Hi\n\nsome text\n\n| a | b |\n|---|---|\n|1|2|"))

if __name__ == "__main__":
    main()
