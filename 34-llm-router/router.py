class LLMRouter:
    def __init__(self):
        self.models = {}  # name -> callable
        self.policy = self.default_policy
    def add(self, name, model, cost=1.0): self.models[name] = (model, cost)
    def default_policy(self, prompt): return "cheap"
    def route(self, prompt):
        model_name = self.policy(prompt)
        return self.models[model_name][0](prompt), model_name

if __name__ == "__main__":
    r = LLMRouter()
    r.add("cheap", lambda p: f"[cheap] {p}")
    r.add("smart", lambda p: f"[smart] {p}", cost=10)
    print(r.route("what is 2+2?"))
