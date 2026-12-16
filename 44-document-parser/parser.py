import os
class DocParser:
    def parse_pdf(self, path):
        try:
            from pypdf import PdfReader
            return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        except Exception as e:
            return "pdf parse unavailable: %s" % e
    def parse_txt(self, path): return open(path).read()
    def parse(self, path):
        ext = os.path.splitext(path)[1].lower()
        return self.parse_pdf(path) if ext == ".pdf" else self.parse_txt(path)
if __name__ == "__main__":
    open("demo.txt", "w").write("This is a test document for the parser.")
    print(DocParser().parse("demo.txt"))
