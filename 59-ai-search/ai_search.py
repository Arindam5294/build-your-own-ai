class AISearch:
    def __init__(self, searcher, llm): self.search, self.llm = searcher, llm
    def query(self, q, k=3):
        results = self.search(q, k)
        context = "\n".join("%d. %s" % (i+1, r) for i, r in enumerate(results))
        return self.llm("Answer using these sources:\n%s\n\nQuestion: %s" % (context, q)), results
def fake_search(q, k): return ["res%d about %s" % (i, q) for i in range(k)]
def fake_llm(prompt): return "Answer derived from sources: " + prompt.split("Question: ")[-1][:30]
if __name__ == "__main__":
    s = AISearch(fake_search, fake_llm)
    ans, sources = s.query("What is Solana?")
    print("answer:", ans, "| sources:", sources)
