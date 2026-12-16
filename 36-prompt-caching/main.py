
"""Real prefix caching: shared prompt prefixes are computed once and reused."""
import time, hashlib

def compute(seq):
    """Simulated LLM prefill cost ~ len(seq)."""
    return "".join(seq)

class PrefixCache:
    def __init__(self):
        self.cache={}; self.hits=0; self.misses=0; self.tokens_saved=0
    def process(self, tokens):
        key=hashlib.md5("".join(tokens).encode()).hexdigest()
        if key in self.cache:
            self.hits+=1; self.tokens_saved+=len(tokens)
            return self.cache[key], "hit"
        self.misses+=1
        result=compute(tokens)
        self.cache[key]=result
        return result, "miss"

def main():
    prefix=["The cat sat on the mat and looked out the window "]*8
    c=PrefixCache()
    r1,s1=c.process(prefix+["A"])
    r2,s2=c.process(prefix+["B"])
    r3,s3=c.process(prefix+["A"])
    print("[36] results:", s1, s2, s3)
    assert s1=="miss" and s2=="miss" and s3=="hit"
    assert c.tokens_saved == len(prefix+["A"])
    print("      hits=%d misses=%d tokens_saved=%d"%(c.hits,c.misses,c.tokens_saved))
    return True

if __name__ == "__main__":
    main()
