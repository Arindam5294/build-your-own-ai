
"""simpleembed.py - a small real Word2Vec-style skip-gram trainer (pure numpy)."""
import re, numpy as np

def tokenize(text): return re.findall(r"\b[a-z']+\b", text.lower())

def build_vocab(sentences):
    vocab=[]
    for s in sentences:
        for w in tokenize(s):
            if w not in vocab: vocab.append(w)
    return vocab

def train_skipgram(sentences, dim=24, window=2, epochs=120, lr=0.1, seed=43):
    vocab = build_vocab(sentences); V=len(vocab)
    idx = {w:i for i,w in enumerate(vocab)}
    rng = np.random.default_rng(seed)
    E = rng.normal(0, 0.5, (V, dim))     # input vectors
    U = rng.normal(0, 0.5, (V, dim))     # output vectors
    pairs=[]
    for s in sentences:
        toks=[idx[w] for w in tokenize(s) if w in idx]
        for ci,c in enumerate(toks):
            for j in range(max(0,ci-window), min(len(toks), ci+window+1)):
                if j!=ci: pairs.append((c,toks[j]))
    for _ in range(epochs):
        for c,t in pairs:
            vc=E[c]; z=U@vc
            z-=z.max(); p=np.exp(z); p/=p.sum()
            grad=p.copy(); grad[t]-=1.0
            U -= lr*np.outer(grad, vc)      # dB output
            E[c] -= lr*(U.T@grad)           # dE input column
    return vocab, E

def embed_doc(vocab, E, text):
    v=np.zeros(E.shape[1]); n=0
    for w in tokenize(text):
        if w in vocab:
            v+=E[vocab.index(w)]; n+=1
    return v/n if n else v

def cosine(a,b):
    return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
