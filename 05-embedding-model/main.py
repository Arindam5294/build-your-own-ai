
"""Real Word2Vec skip-gram embeddings trained with numpy."""
import os,sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simpleembed import train_skipgram, cosine

CORPUS = [
 "the king rules the castle",
 "the queen rules the castle",
 "a king sits on the throne",
 "a queen sits on the throne",
 "the dog runs very fast in the park",
 "the cat sleeps all day long",
 "birds fly high in the sky",
 "the river flows gently through the valley",
]

def main():
    vocab, E = train_skipgram(CORPUS, dim=24, epochs=150)
    for w in ["king","queen","dog","cat"]:
        assert w in vocab
    k=E[vocab.index("king")]; q=E[vocab.index("queen")]; d=E[vocab.index("dog")]
    sim_kq = cosine(k,q); sim_kd = cosine(k,d)
    print(f"[05] sim(king,queen)={sim_kq:.3f}  sim(king,dog)={sim_kd:.3f}")
    assert sim_kq > sim_kd, "king should be closer to queen than to dog"
    # show neighbors of 'king'
    scores=sorted(((cosine(k,E[i]),vocab[i]) for i in range(len(vocab))), reverse=True)
    print("  king neighbors:", [w for _,w in scores[:4]])
    return True

if __name__ == "__main__":
    main()
