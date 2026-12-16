# 47 TTS (text-to-speech)
Real TTS: uses **gTTS** (Google TTS) when reachable, otherwise falls back to a
pure-Python **formant WAV synthesizer** that renders the utterance to a real audio
file.
Run: `python 47-tts/main.py`
