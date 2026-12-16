import torch, torch.nn as nn

class EmbeddingModel(nn.Module):
    def __init__(self, vocab, dim=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)
        self.dim = dim
    def forward(self, idx):
        # idx: (B, ctx) -> mean pool -> (B, dim) -> head -> (B, vocab)
        return self.head(self.emb(idx).mean(dim=1))

def train_cbow(corpus, vocab, dim=16, epochs=30):
    torch.manual_seed(1)
    stoi = {w: i for i, w in enumerate(vocab)}
    ids = [stoi[w] for w in corpus]
    model = EmbeddingModel(len(vocab), dim)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    lossf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        total = 0.0
        for ctx in range(2, len(ids)-2):
            ctx_ids = ids[ctx-2:ctx] + ids[ctx+1:ctx+3]
            target = ids[ctx]
            logits = model(torch.tensor([ctx_ids]))  # batch dim
            loss = lossf(logits, torch.tensor([target]))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
    return model

if __name__ == "__main__":
    vocab = ["king", "queen", "man", "woman", "prince", "princess", "the", "and"]
    corpus = ["king", "man", "queen", "woman", "prince", "princess",
              "king", "prince", "queen", "princess", "man", "woman"] * 5
    m = train_cbow(corpus, vocab)
    print("embedding dim:", m.dim, "| vocab:", len(vocab))
