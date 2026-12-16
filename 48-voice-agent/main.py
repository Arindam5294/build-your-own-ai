
"""Voice agent: audio intent detection (feature) -> response -> synthesized speech."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def make_tone(freq=900, dur=0.4, sr=16000):
    t=np.arange(int(sr*dur))/sr
    return np.sin(2*np.pi*freq*t)

def dominant_freq(x, sr=16000):
    fft=np.abs(np.fft.rfft(x))
    return float(np.fft.rfftfreq(len(x),1/sr)[np.argmax(fft)])

def decide_response(freq):
    if freq < 700: return "Temperature is normal"
    if freq < 1200: return "I found three matching results"
    return "Could you please repeat that"

def synthesize_audio(text, path):
    import importlib
    try:
        from gtts import gTTS
        gTTS(text).save(path); return "gtts"
    except Exception:
        pass
    # simple tone response
    import struct
    sr=16000; t=np.arange(sr)//sr
    x=0.5*np.sin(2*np.pi*440*t)
    pcm=b"".join(struct.pack("<h",int(v*30000)) for v in x[:sr//2])
    hdr=b"RIFF"+struct.pack("<I",36+len(pcm))+b"WAVEfmt "+struct.pack("<IHHIIHH",16,1,1,sr,sr*2,2,16)+b"data"+struct.pack("<I",len(pcm))
    open(path,"wb").write(hdr+pcm); return "wav"

def main():
    path=os.path.join(os.path.dirname(__file__),"voice_output.audio")
    audio=make_tone(freq=900)
    freq=dominant_freq(audio)
    response=decide_response(freq)
    mode=synthesize_audio(response, path)
    print("[48] detected freq=%.0f Hz -> response='%s' (%s audio)"%(freq,response,mode))
    assert "results" in response
    assert os.path.getsize(path) > 500
    return True

if __name__ == "__main__":
    main()
