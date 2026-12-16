import os,sys
sys.path.insert(0, os.path.dirname(__file__))
import main
def test_embedding_semantics():
    main.main()
def test_skipgram_shapes():
    import numpy as np
    from simpleembed import train_skipgram
    vocab,E = train_skipgram(["the king rules castle","the queen rules castle"], dim=8, epochs=10)
    assert E.shape == (len(vocab),8)
