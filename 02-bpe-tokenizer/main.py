
"""Real BY-Pair-Encoding tokenizer from scratch (pure Python)."""
import re, collections

class BPE:
    def __init__(self, num_merges=60):
        self.num_merges = num_merges
        self.merges = []
        self.vocab = None
        self.token_to_id = None

    def _word_freqs(self, text):
        return collections.Counter(re.findall(r"\S+", text.lower()))

    def train(self, text):
        wf = self._word_freqs(text)
        splits = {w: [c for c in w] for w in wf}
        chars = set()
        for w in wf:
            for c in w: chars.add(c)
        base = sorted(chars)
        for _ in range(self.num_merges):
            pair_counts = collections.Counter()
            for w, parts in splits.items():
                for i in range(len(parts)-1):
                    pair_counts[(parts[i], parts[i+1])] += wf[w]
            if not pair_counts: break
            best = max(pair_counts, key=lambda p: (pair_counts[p], p))
            self.merges.append(best)
            for w, parts in splits.items():
                np_, i = [], 0
                while i < len(parts):
                    if i < len(parts)-1 and (parts[i], parts[i+1]) == best:
                        np_.append(parts[i]+parts[i+1]); i += 2
                    else:
                        np_.append(parts[i]); i += 1
                splits[w] = np_
        self.vocab = list(base) + [a+b for a,b in self.merges]
        self.token_to_id = {t:i for i,t in enumerate(self.vocab)}

    def encode_word(self, word):
        parts = list(word)
        for a, b in self.merges:
            np_ = []; i = 0
            while i < len(parts):
                if i < len(parts)-1 and parts[i]==a and parts[i+1]==b:
                    np_.append(a+b); i += 2
                else:
                    np_.append(parts[i]); i += 1
            parts = np_
        return parts

    def encode(self, text):
        ids = []
        for w in re.findall(r"\S+", text.lower()):
            for tok in self.encode_word(w):
                ids.append(self.token_to_id[tok])
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

def main():
    corpus = ("the quick brown fox jumps over the lazy dog " * 40 +
              "the quick fox quick brown quick lazy dog quick " * 20)
    bpe = BPE(num_merges=40)
    bpe.train(corpus)
    for w in ["the","quick","brown","fox","jumps","over","lazy","dog"]:
        ids = bpe.encode(w)
        assert bpe.decode(ids) == w, (w, bpe.decode(ids))
    assert len(bpe.merges) > 0 and len(bpe.vocab) > len(set(corpus.replace(" ","")))
    print(f"[02] BPE vocab_size={len(bpe.vocab)} merges={len(bpe.merges)}")
    print("  'quick' -> ids", bpe.encode("quick"), "decode ->", bpe.decode(bpe.encode("quick")))
    return True

if __name__ == "__main__":
    main()
