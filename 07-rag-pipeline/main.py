
"""Real Retrieval-Augmented Generation: embed docs, retrieve, synthesize an answer."""
import os,sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simpleembed import train_skipgram, embed_doc, cosine

DOCS = [
 ("climate","Climate change is driven by greenhouse gas emissions from burning fossil fuels."),
 ("climate2","Rising temperatures melt polar ice and raise sea levels across the globe."),
 ("finance","Inflation reduces purchasing power and pushes central banks to raise interest rates."),
 ("ai","Large language models are trained on vast text corpora with billions of parameters."),
 ("ai2","Retrieval augmented generation combines a retriever with a generator to ground answers."),
 ("space","The James Webb telescope observes distant galaxies in infrared light."),
]

def build_index(docs, vocab, E):
    idx=[]
    for tag,text in docs:
        # embed each sentence
        sents=[s.strip() for s in text.split(".") if s.strip()]
        vecs=[embed_doc(vocab,E,s) for s in sents]
        idx.append((tag,sents,vecs))
    return idx

def retrieve(query, idx, vocab, E, k=2):
    q=embed_doc(vocab,E,query)
    scored=[]
    for tag,sents,vecs in idx:
        for j,v in enumerate(vecs):
            scored.append((cosine(q,v), tag, sents[j]))
    scored.sort(reverse=True)
    return scored[:k]

def answer(query, idx, vocab, E):
    hits=retrieve(query, idx, vocab, E, k=2)
    if not hits: return "no evidence found", []
    # synthesize: take best evidence sentence(s)
    best = hits[0][2]
    return best, [h[1] for h in hits]

def main():
    text = " ".join(t for _,t in DOCS)
    vocab,E = train_skipgram([t for _,t in DOCS], dim=24, epochs=120)
    idx=build_index(DOCS, vocab, E)
    ans, tags = answer("how does inflation affect the economy", idx, vocab, E)
    print("[07] answer ->", ans)
    print("  evidence tags:", tags)
    assert "inflation" in ans.lower() or "interest" in ans.lower() or "purchasing" in ans.lower()
    ans2,_ = answer("what is retrieval augmented generation", idx, vocab, E)
    assert "retrieval" in ans2.lower() or "retriever" in ans2.lower() or "generator" in ans2.lower()
    return True

if __name__ == "__main__":
    main()
