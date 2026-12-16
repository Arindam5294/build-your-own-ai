import os,sys
sys.path.insert(0, os.path.dirname(__file__))
import main
def test_train():
    text=main.load_corpus().lower(); vocab=sorted(set(text))
    m=main.GPT2Small(len(vocab), d=16, H=2, layers=1, T=16)
    losses,_,_=m.train(text, epochs=50, bs=8, T=16, lr=0.3)
    assert losses[-1] < losses[0]
def test_generate():
    text="to be or not to be that is the question "; vocab=sorted(set(text))
    m=main.GPT2Small(len(vocab), d=8, H=2, layers=1, T=16)
    losses,stoi,v=m.train(text, epochs=30, bs=8, T=16, lr=0.3)
    s=m.generate(text, stoi, v, prompt="to", n=20)
    assert len(s)>=20
