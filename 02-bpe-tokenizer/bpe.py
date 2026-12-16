from collections import Counter

def get_stats(ids):
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, idx):
    newids, i = [], 0
    while i < len(ids):
        if i < len(ids)-1 and (ids[i], ids[i+1]) == pair:
            newids.append(idx); i += 2
        else:
            newids.append(ids[i]); i += 1
    return newids

class BPE:
    def __init__(self, num_merges=100):
        self.num_merges = num_merges
        self.merges = {}
    def train(self, text):
        ids = list(text.encode("utf-8"))
        for i in range(self.num_merges):
            stats = get_stats(ids)
            if not stats or len(ids) < 2:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            self.merges[pair] = idx
            ids = merge(ids, pair, idx)
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while True:
            stats = get_stats(ids)
            if not stats:
                break
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids
    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

if __name__ == "__main__":
    bpe = BPE(50)
    bpe.train("low low low low low lowest lowest newer newest")
    tok = bpe.encode("lowest newer")
    print("encoded:", tok, "decoded:", bpe.decode(tok))
