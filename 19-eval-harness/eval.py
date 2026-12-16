import math, numpy as np

def accuracy(preds, labels): return np.mean([p == l for p, l in zip(preds, labels)])
def precision_recall(preds, labels, pos=1):
    tp = sum(1 for p, l in zip(preds, labels) if p == pos and l == pos)
    fp = sum(1 for p, l in zip(preds, labels) if p == pos and l != pos)
    fn = sum(1 for p, l in zip(preds, labels) if p != pos and l == pos)
    p = tp/(tp+fp) if tp+fp else 0; r = tp/(tp+fn) if tp+fn else 0
    return p, r, (2*p*r/(p+r) if p+r else 0)

def perplexity(log_probs, n):
    return math.exp(-sum(log_probs) / n)

def rouge_l_simple(ref, hyp):
    # F1 over unigram overlap
    r = ref.split(); h = hyp.split(); common = len(set(r) & set(h))
    prec = common/len(h) if h else 0; rec = common/len(r) if r else 0
    return 2*prec*rec/(prec+rec) if prec+rec else 0

class EvalHarness:
    def __init__(self, model, dataset): self.model = model; self.dataset = dataset
    def run(self):
        preds, labels = [], []
        for x, y in self.dataset:
            preds.append(self.model(x)); labels.append(y)
        return {"accuracy": accuracy(preds, labels)}

if __name__ == "__main__":
    print("acc:", accuracy([1, 2, 3], [1, 2, 4]))
    print("prec/rec/f1:", precision_recall([1, 1, 0], [1, 0, 0]))
    print("perplexity:", perplexity([-0.1, -0.4, -0.2], 3))
    print("rouge-l:", rouge_l_simple("the cat sat", "the cat"))
