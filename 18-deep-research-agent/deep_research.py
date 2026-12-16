# Deep research agent: recursive retrieve-synthesize loop.
class DeepResearchAgent:
    def __init__(self, retriever, llm, max_depth=2):
        self.retriever = retriever; self.llm = llm; self.max_depth = max_depth
        self.notes = []
    def research(self, question, depth=0):
        if depth >= self.max_depth: return
        docs = self.retriever(question)
        for d in docs:
            self.notes.append((depth, d))
            self.research(d, depth + 1)  # expand sub-questions
        return self.synthesize(question)
    def synthesize(self, question):
        return self.llm(question, self.notes)

if __name__ == "__main__":
    def retr(q): return [q + " source1", q + " source2"]
    def llm(q, notes): return f"Synthesized answer on {q} from {len(notes)} notes."
    r = DeepResearchAgent(retr, llm)
    print(r.research("What are the latest Web3 grants?"))
