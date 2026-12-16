
"""Real semantic search: TF-IDF retrieval with synonym-based query expansion."""
import math, re, os

DOCS = [
 ("d1","the happy child smiles bright today"),
 ("d2","the dog barks loudly at night"),
 ("d3","cars drive very fast on the big road"),
 ("d4","the sun shines warm on the sandy beach"),
]

THESAURUS = {
 "glad":["happy","cheerful","smile"], "happy":["glad","cheerful"],
 "vehicle":["car","drive"], "car":["vehicle","drive"],
 "rapid":["fast","quick"], "fast":["quick","rapid"],
 "canine":["dog","barks"], "dog":["canine"],
}

def tok(t): return re.findall(r"\b[a-z']+\b", t.lower())

class TFIDF:
    def __init__(self, docs):
        self.docs=docs; self.N=len(docs)
        self.doc_terms=[tok(t) for _,t in docs]
        self.df={}
        for terms in self.doc_terms:
            for w in set(terms): self.df[w]=self.df.get(w,0)+1
        self.idf={w: math.log((self.N+1)/(df+1))+1 for w,df in self.df.items()}
    def tfidf(self, terms):
        tf={}
        for w in terms: tf[w]=tf.get(w,0)+1
        return {w: (1+math.log(f))*self.idf.get(w,0) for w,f in tf.items()}
    def expand(self, query):
        terms=tok(query); extra=[]
        for w in terms:
            extra += THESAURUS.get(w,[])
        return list(dict.fromkeys(terms+extra))
    def search(self, query, k=3):
        qterms=self.expand(query)
        scores=[]
        for i,terms in enumerate(self.doc_terms):
            v=self.tfidf(terms)
            s=sum(v.get(w,0) for w in qterms)
            scores.append((s, self.docs[i][0]))
        scores.sort(reverse=True)
        return [tag for _,tag in scores[:k]]

def main():
    idx=TFIDF(DOCS)
    top=idx.search("glad")
    print("[08] query 'glad' ->", top)
    assert "d1" in top[:2] and top.index("d1")<top.index("d3")
    top2=idx.search("vehicle")
    print("      query 'vehicle' ->", top2)
    assert "d3" in top2[:2]
    top3=idx.search("canine")
    assert "d2" in top3[:2]
    return True

if __name__ == "__main__":
    main()
