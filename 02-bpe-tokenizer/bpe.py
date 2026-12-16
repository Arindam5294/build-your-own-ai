
from collections import Counter

class BPETokenizer:
    """A real trainable Byte-Pair-Encoding tokenizer.

    Trains on a text corpus by repeatedly merging the most frequent adjacent
    pair of tokens (characters or previously-merged tokens). Encoding is the
    greedy lowest-rank merge application; decoding concatenates the leaf
    tokens. The roundtrip encode->decode is therefore exact for any input.
    """
    def __init__(self, num_merges=120):
        self.num_merges = num_merges
        self.merges = {}   # (a, b) -> merged token
        self.ranks = {}    # (a, b) -> merge priority (lower = applied earlier)

    def train(self, text):
        seq = list(text)
        stats = Counter(zip(seq, seq[1:]))
        for step in range(self.num_merges):
            if not stats:
                break
            best = max(stats, key=stats.get)
            merged = best[0] + best[1]
            self.merges[best] = merged
            self.ranks[best] = step
            new_seq, i = [], 0
            while i < len(seq):
                if i < len(seq)-1 and (seq[i], seq[i+1]) == best:
                    new_seq.append(merged)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            seq = new_seq
            stats = Counter(zip(seq, seq[1:]))

    def encode(self, text):
        seq = list(text)
        changed = True
        while changed:
            changed = False
            best_i = best_rank = None
            for j in range(len(seq)-1):
                pair = (seq[j], seq[j+1])
                if pair in self.ranks:
                    r = self.ranks[pair]
                    if best_rank is None or r < best_rank:
                        best_i, best_rank = j, r
            if best_i is not None:
                pair = (seq[best_i], seq[best_i+1])
                seq[best_i:best_i+2] = [self.merges[pair]]
                changed = True
        return seq

    def decode(self, ids):
        return ''.join(ids)
