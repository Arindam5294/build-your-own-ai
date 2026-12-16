# Retrieval-Augmented Generation pipeline (retriever + LLM)
import numpy as np

class Retriever:
    def __init__(self):
        self.docs = []; self.embs = []
    def add(self, doc, emb):
        self.docs.append(doc); self.embs.append(np.array(emb))
    def retrieve(self, q_emb, k=2):
        d = [np.linalg.norm(q_emb - e) for e in self.embs]
        order = np.argsort(d)[:k]
        return [self.docs[i] for i in order]

class RAG:
    def __init__(self, retriever, llm):
        self.retriever = retriever; self.llm = llm
    def answer(self, question, q_emb):
        ctx = self.retriever.retrieve(q_emb)
        prompt = "Context:\n" + "\n".join(f"- {c}" for c in ctx) + "\n\nQuestion: " + question
        return self.llm(prompt), ctx

def fake_llm(prompt):
    return f"[simulated answer using: {prompt.split('Question: ')[-1][:40]}...]"

if __name__ == "__main__":
    r = Retriever()
    r.add("Bitcoin is a decentralized digital currency.", [1, 0, 0])
    r.add("Ethereum supports smart contracts.", [0, 1, 0])
    r.add("Solana is a high-throughput blockchain.", [0, 0, 1])
    rag = RAG(r, fake_llm)
    ans, ctx = rag.answer("What is Bitcoin?", [0.9, 0.1, 0.1])
    print("answer:", ans, "| ctx:", ctx)
