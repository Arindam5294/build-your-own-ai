import re, collections
class Autocomplete:
    def __init__(self, text): self.freq = collections.Counter(re.findall(r"\w+", text.lower()))
    def suggest(self, prefix, k=5):
        p = prefix.lower(); return [w for w, _ in self.freq.most_common() if w.startswith(p)][:k]
if __name__ == "__main__":
    a = Autocomplete("the quick brown fox jumps over the lazy dog the quick")
    print(a.suggest("qu"))
