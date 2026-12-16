
import sys
from bpe import BPETokenizer

def main(path):
    text = open(path, encoding='utf-8', errors='ignore').read()[:50000]
    tok = BPETokenizer(num_merges=120)
    tok.train(text)
    sample = "the quick brown fox jumps over the lazy dog"
    ids = tok.encode(sample)
    print("tokens:", ids)
    print("decoded:", tok.decode(ids))
    print("num merges learned:", len(tok.merges))
    print("roundtrip ok:", tok.decode(ids) == "the quick brown fox jumps over the lazy dog")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../../tiny_shakespeare.txt")
