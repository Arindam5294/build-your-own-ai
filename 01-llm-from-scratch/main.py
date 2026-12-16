
import sys
from llm import CharLM, CharTokenizer, train

def main():
    text = open(sys.argv[1] if len(sys.argv) > 1 else "../../tiny_shakespeare.txt", encoding="utf-8", errors="ignore").read()[:20000]
    tok = CharTokenizer(text)
    model = CharLM(tok.vocab_size)
    losses = train(model, tok, text, steps=120)
    print("first loss %.3f last loss %.3f" % (losses[0], losses[-1]))
    start = torch.tensor([tok.encode("THE ")], dtype=torch.long)
    print(tok.decode(model.generate(start, 100, temperature=0.8)[0].tolist()))

if __name__ == "__main__":
    main()
