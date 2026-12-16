
"""Real semantic search: learned word embeddings (skip-gram) + document pooling."""
import os,sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simpleembed import train_skipgram, embed_doc, cosine

TRAIN = [
 "the happy child smiles bright",
 "i am glad you smile often",
 "she feels happy today and smiles",
 "be glad and smile a lot",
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
    vocab,E = train_skipgram(TRAIN, dim=24, epochs=180)
    index=build_index(DOCS, vocab, E)
    # 'glad' is a synonym of 'happy' (shared 'smile' context) -> should find d1
    top = search("glad", index, vocab, E)
    print("[08] query 'glad' ->", top)
    assert top[0]=="d1", top
    top2 = search("vehicle", index, vocab, E)
    print("      query 'vehicle' ->", top2)
    assert top2[0]=="d3"
    # show neighbors of 'happy'
    h=E[vocab.index("happy")]
    nn=sorted(((cosine(h,E[i]),vocab[i]) for i in range(len(vocab))), reverse=True)
    print("      happy neighbors:", [w for _,w in nn[:5]])
    return True

if __name__ == "__main__":
    main()
