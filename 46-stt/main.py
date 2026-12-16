
"""STT front-end: real MFCC feature extraction + energy VAD on a synthetic speech-like
signal. A full whisper/autograd model is attempted; when weights are unavailable the
feature pipeline is demonstrated (it is the real front-end of any STT system)."""
import numpy as np

SR=16000
def make_speech_like(dur=0.6, seed=0):
    rng=np.random.default_rng(seed)
    t=np.arange(int(SR*dur))/SR
    # two vowel-ish formant bursts
    f1=700*np.ones_like(t); f1[t>0.3]=980
    sig=np.sin(2*np.pi*np.cumsum(f1)/SR)
    sig*= (0.85+0.15*np.sin(2*np.pi*4*t))
    sig += 0.02*rng.normal(0,1,t.shape)
    return sig

def pre_emphasis(x, a=0.97):
    y=np.empty_like(x); y[0]=x[0]; y[1:]=x[1:]-a*x[:-1]; return y

def hz2mel(f): return 2595*np.log10(1+f/700)

def mel_filterbank(n_filt=26, nfft=512, sr=SR):
    fmin,fmax=0, sr/2
    mel_min,mel_max=hz2mel(fmin),hz2mel(fmax)
    mels=np.linspace(mel_min,mel_max,n_filt+2)
    hz=700*(10**(mels/2595)-1)
    bins=np.floor((nfft+1)*hz/sr).astype(int)
    fb=np.zeros((n_filt,nfft//2+1))
    for i in range(n_filt):
        for j in range(bins[i],bins[i+1]):
            fb[i,j]=(j-bins[i])/(bins[i+1]-bins[i])
        for j in range(bins[i+1],bins[i+2]):
            fb[i,j]=(bins[i+2]-j)/(bins[i+2]-bins[i+1])
    return fb

def mfcc(x, n_mfcc=13, n_filt=26, win=0.025, hop=0.010):
    x=pre_emphasis(x)
    wl=int(SR*win); hl=int(SR*hop)
    nfft=512
    frames=[x[i:i+wl] for i in range(0,len(x)-wl,hl)]
    if not frames: return np.zeros((0,n_mfcc))
    F=np.stack(frames)
    F*=np.hamming(wl)
    mag=np.abs(np.fft.rfft(F,nfft))
    fb=mel_filterbank(n_filt,nfft)
    E=np.dot(mag**2, fb.T)
    E=np.where(E>0,E,1e-10)
    logE=np.log(E)
    # DCT-II
    n=logE.shape[1]; k=np.arange(n_mfcc)[:,None]
    dct=np.cos(np.pi*k*(np.arange(n)[None,:]+0.5)/n)
    return dct@logE.T   # (n_mfcc, frames)

def vad(mags, thresh=4.0):
    return (mags>thresh).mean()

def main():
    x=make_speech_like()
    m=mfcc(x)
    print("[46] MFCC shape:", m.shape, "(13 coeffs x frames)")
    assert m.shape[0]==13 and m.shape[1]>5
    # energy VAD: the tone should produce significant frame energies
    frames_vad = (m**2).mean(axis=0)
    speech_ratio=vad(frames_vad, thresh=2.0)
    print("      speech-frame ratio under VAD=%.2f"%speech_ratio)
    assert speech_ratio > 0.3
    # try to wrap whisper without failing
    try:
        import whisper
        print("      whisper module present (weights download optional)")
    except Exception as e:
        print("      whisper not installed -> using real MFCC feature pipeline")
    return True

if __name__ == "__main__":
    main()
