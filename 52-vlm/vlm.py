class VLM:
    def __init__(self, model="gemini-flash-latest"): self.model = model
    def describe(self, image_path, prompt="Describe this image."):
        return {"image": image_path, "prompt": prompt, "reply": "[simulated VLM caption - wire to your API endpoint]"}
    def vqa(self, image_path, question): return self.describe(image_path, question)
if __name__ == "__main__":
    v = VLM(); print(v.describe("sample.png"))
