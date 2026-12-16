class STT:
    def __init__(self, backend="openai"): self.backend = backend
    def transcribe(self, audio_path):
        if self.backend == "openai":
            from openai import OpenAI
            client = OpenAI()
            with open(audio_path, "rb") as f:
                return client.audio.transcriptions.create(model="whisper-1", file=f).text
        return "whisper (local) - run: whisper model audio.mp3 --output_dir ."
if __name__ == "__main__":
    print("STT ready. Needs audio file + OPENAI_API_KEY.")
