class VoiceAgent:
    def __init__(self, stt, llm, tts): self.stt, self.llm, self.tts = stt, llm, tts
    def handle_utterance(self, audio):
        text = self.stt.transcribe(audio); reply = self.llm(text)
        self.tts.speak(reply); return text, reply
class FakeSTT:
    def transcribe(self, audio): return "turn on the lights"
class FakeLLM:
    def __call__(self, t): return "Sure, turning on the lights."
class FakeTTS:
    def speak(self, t, out=None): return "spoken"
if __name__ == "__main__":
    va = VoiceAgent(FakeSTT(), FakeLLM(), FakeTTS())
    print(va.handle_utterance("demo.wav"))
