import torch, torch.nn as nn

class EmbeddingModel(nn.Module):
    def __init__(self, vocab, dim=16):
        super().__init__(); self.emb = nn.Embedding(vocab, dim); self.dim = dim
    def forward(self, idx): return self.emb(idx).mean(dim=1)  # mean-pooled sentence embedding

# Simple Skip-gram / CBOW training on toy corpus
def train_cbow(corpus, vocab, dim=16, epochs=50):
    torch.manual_seed(1)
    stoi = {w:i for i,w in enumerate(vocab)}
    ids = [stoi[w] for w in corpus]
    model = EmbeddingModel(len(vocab), dim)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    lossf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        for ctx in range(2, len(ids)-2):
            # window of 2 -> predict middle
            ctx_ids = ids[ctx-2:ctx] + ids[ctx+1:ctx+3]
            target = ids[ctx]
            emb = model(torch.tensor(ctx_ids)).unsqueeze(0)   # (1, dim)
            # projection head
            logits = nn.Linear(dim, len(vocab))(emb)
            loss = lossf(logits, torch.tensor([target]))
            opt.zero_grad(); loss.backward(); opt.step()
    return model

if __name__ == "__main__":
    vocab = ["king", "queen", "man", "woman", "prince", "princess", "the", "and"]
    corpus = ["king", "man", "queen", "woman", "prince", "princess", "king", "prince",
              "queen", "princess", "man", "woman"] * 5
    m = train_cbow(corpus, vocab)
    print("embedding dim:", m.dim, "| vocab:", len(vocab))
