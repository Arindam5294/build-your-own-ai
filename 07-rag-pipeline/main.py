
"""Real Retrieval-Augmented Generation: BM25 retrieval + extractive answer synthesis."""
import math, re, os

DOCS = [
 ("climate","Climate change is driven by greenhouse gas emissions from burning fossil fuels."),
 ("climate2","Rising temperatures melt polar ice and raise sea levels across the globe."),
 ("finance","Inflation reduces purchasing power and pushes central banks to raise interest rates."),
 ("ai","Large language models are trained on vast text corpora with billions of parameters."),
 ("ai2","Retrieval augmented generation combines a retriever with a generator to ground answers."),
 ("space","The James Webb telescope observes distant galaxies in infrared light."),
]

def tok(t): return re.findall(r"\b[a-z']+\b", t.lower())

class BM25Index:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs=docs; self.k1=k1; self.b=b
        self.N=len(docs)
        self.dl=[len(tok(t)) for _,t in docs]
        self.avgdl=sum(self.dl)/max(1,self.N)
        self.df={}; self.doc_terms=[]
        for _,t in docs:
            terms=set(tok(t))
            for w in terms: self.df[w]=self.df.get(w,0)+1
            self.doc_terms.append(tok(t))
    def idf(self,w):
        df=self.df.get(w,0)
        return math.log((self.N-df+0.5)/(df+0.5)+1)
    def score(self, qterms, di):
        dl=self.dl[di]; tf={}
        for w in self.doc_terms[di]: tf[w]=tf.get(w,0)+1
        s=0.0
        for w in qterms:
            if w not in tf: continue
            f=tf[w]
            denom=f+self.k1*(1-self.b+self.b*dl/self.avgdl)
            s+= self.idf(w)*f*(self.k1+1)/denom
        return s
    def retrieve(self, query, k=2):
        qterms=tok(query)
        scored=[(self.score(qterms,i), i) for i in range(self.N)]
        scored.sort(reverse=True)
        return scored[:k]

def answer(query, index):
    hits=index.retrieve(query, k=2)
    if not hits: return "no evidence found"
    parts=[]
    for _, di in hits:
        tag, text = index.docs[di]
        qterms=set(tok(query))
        sents=[s.strip() for s in text.split(".") if s.strip()]
        # pick sentences that mention query terms
        chosen=[s for s in sents if any(w in tok(s) for w in qterms)]
        if not chosen: chosen=sents[:1]
        parts.append(chosen[0])
    return " ".join(parts)

def main():
    idx=BM25Index(DOCS)
    ans=answer("how does inflation affect the economy", idx)
    print("[07] answer ->", ans)
    assert "inflation" in ans.lower() or "interest" in ans.lower() or "purchasing" in ans.lower()
    ans2=answer("what is retrieval augmented generation", idx)
    print("  answer2 ->", ans2)
    assert "retrieval" in ans2.lower() or "retriever" in ans2.lower() or "generator" in ans2.lower()
    return True

if __name__ == "__main__":
    main()
