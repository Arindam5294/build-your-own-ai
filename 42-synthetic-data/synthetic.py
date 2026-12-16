import random, json

class SyntheticDataGen:
    def __init__(self, seed=0): random.seed(seed)
    def qa(self, topic, n=5):
        out = []
        for i in range(n):
            out.append({"instruction": "Explain %s concept %d." % (topic, i+1),
                        "response": "%s concept %d has these key properties..." % (topic, i+1)})
        return out
    def rewrite(self, text, style="simplified"): return "[%s] %s" % (style, text)
    def to_jsonl(self, items, path):
        with open(path, "w") as f:
            for it in items: f.write(json.dumps(it) + "\n")
        return path
if __name__ == "__main__":
    g = SyntheticDataGen(); data = g.qa("zero-knowledge proofs", 3)
    print(g.to_jsonl(data, "sample.jsonl"))
