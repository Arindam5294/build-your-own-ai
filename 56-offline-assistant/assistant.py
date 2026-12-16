import subprocess
class OfflineAssistant:
    def __init__(self, model="sshle/distilbert-base-cased-squad2"): self.model = model
    def answer(self, q, context):
        from transformers import pipeline
        nlp = pipeline("question-answering", model=self.model)
        return nlp(question=q, context=context)["answer"]
    def answer_llamacpp(self, prompt, binary="./llama-cli"):
        return subprocess.run([binary, "-p", prompt], capture_output=True, text=True).stdout
if __name__ == "__main__":
    print("offline assistant ready (needs transformers model download)")
