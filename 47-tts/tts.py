class TTS:
    def __init__(self, backend="pyttsx3"): self.backend = backend
    def speak(self, text, out=None):
        if self.backend == "pyttsx3":
            import pyttsx3
            e = pyttsx3.init(); e.say(text); e.runAndWait(); return "spoken"
        return "tts unavailable (install pyttsx3)"
if __name__ == "__main__":
    print("TTS ready. Needs pyttsx3.")
