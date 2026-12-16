
import os,sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simpleembed import train_skipgram, embed_doc, cosine

TRAIN = [
 "the happy child smiles bright",
 "a glad person smiles too",
 "happy and glad both mean cheerful",
 "she feels happy when she smiles",
 "he is glad and he smiles often",
 "the dog barks loudly at night",
 "cars drive very fast on the road",
 "the sun shines warm on the beach",
]

DOCS = [
 ("d1","the happy child smiles bright today"),
 ("d2","the dog barks loudly at night"),
 ("d3","cars drive very fast on the big road"),
 ("d4","the sun shines warm on the sandy beach"),
]

def build_index(docs, vocab, E):
    return [(tag, embed_doc(vocab,E,text)) for tag,text in docs]

def search(query, index, vocab, E, k=3):
    q=embed_doc(vocab,E,query)
    scored=[(cosine(q,v), tag) for tag,v in index]
    scored.sort(reverse=True)
    return [tag for _,tag in scored[:k]]

def main():
    vocab,E = train_skipgram(TRAIN, dim=32, epochs=400)
    h=E[vocab.index("happy")]; g=E[vocab.index("glad")]; d=E[vocab.index("dog")]
    print("sim(glad,happy)=", round(cosine(g,h),3), " sim(glad,dog)=", round(cosine(g,d),3))
    assert cosine(g,h) > cosine(g,d), "glad should be closer to happy than dog"
    index=build_index(DOCS, vocab, E)
    top = search("glad", index, vocab, E)
    print("[08] query 'glad' ->", top)
    assert "d1" in top[:2] and top.index("d1") < top.index("d3")
    top2 = search("vehicle", index, vocab, E)
    print("      query 'vehicle' ->", top2)
    assert "d3" in top2[:2]
    return True

if __name__ == "__main__":
    main()
