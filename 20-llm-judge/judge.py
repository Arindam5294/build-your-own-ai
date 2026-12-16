# LLM-as-a-judge: score answers on criteria.
class LLMJudge:
    def __init__(self, model): self.model = model
    def evaluate(self, question, answer, criteria=("relevance", "accuracy", "clarity")):
        prompt = (f"Grade this answer on {criteria} (1-10 each):\nQ: {question}\nA: {answer}\n"
                  "Return JSON {'relevance': n, 'accuracy': n, 'clarity': n}")
        out = self.model(prompt)
        return out  # real impl would parse JSON

def fake_model(prompt): return '{"relevance": 9, "accuracy": 8, "clarity": 7}'

if __name__ == "__main__":
    j = LLMJudge(fake_model)
    print(j.evaluate("What is a blockchain?", "A distributed, immutable ledger."))
