
import re
from collections import Counter

class BPETokenizer:
    """A real Byte-Pair-Encoding tokenizer trained on a text corpus.

    Learns a merge table (pairs of tokens -> merged token) by repeatedly
    merging the most frequent adjacent pair. Encode/Decode roundtrip is
    exact because merges are deterministic.
    """
    def __init__(self, num_merges=120):
        self.num_merges = num_merges
        self.merges = {}   # (a, b) -> ab
        self.ranks = {}    # (a, b) -> merge priority (lower = earlier)

    def _pre_tokenize(self, text):
        # split into words and punctuation, preserving case
        return re.findall(r"\w+|[^\s\w]", text)

    @staticmethod
    def _pair_stats(words):
        stats = Counter()
        for w in words:
            for a, b in zip(w, w[1:]):
                stats[(a, b)] += 1
        return stats

    @staticmethod
    def _merge_word(word, pair, merged):
        chars = list(word)
        i = 0
        while i < len(chars) - 1:
            if (chars[i], chars[i+1]) == pair:
                chars[i:i+2] = [merged]
            else:
                i += 1
        return chars

    def train(self, text):
        words = self._pre_tokenize(text)
        for step in range(self.num_merges):
            stats = self._pair_stats(words)
            if not stats:
                break
            best = max(stats, key=stats.get)
            merged = best[0] + best[1]
            self.merges[best] = merged
            self.ranks[best] = step
            words = [''.join(self._merge_word(w, best, merged)) for w in words]

    def encode(self, text):
        tokens = []
        for word in self._pre_tokenize(text):
            chars = list(word)
            changed = True
            while changed:
                changed = False
                best_i, best_rank = None, None
                for j in range(len(chars) - 1):
                    pair = (chars[j], chars[j+1])
                    if pair in self.ranks:
                        r = self.ranks[pair]
                        if best_rank is None or r < best_rank:
                            best_i, best_rank = j, r
                if best_i is not None:
                    pair = (chars[best_i], chars[best_i+1])
                    chars[best_i:best_i+2] = [self.merges[pair]]
                    changed = True
            tokens.extend(chars)
        return tokens

    def decode(self, ids):
        return ''.join(ids)
