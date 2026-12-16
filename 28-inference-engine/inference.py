import numpy as np

class Linear:
    def __init__(self, W, b=None):
        self.W = W; self.b = b
    def __call__(self, x): return x @ self.W + (self.b if self.b is not None else 0)

def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
def softmax(x): e = np.exp(x - x.max()); return e / e.sum()

class TinyInferenceEngine:
    def __init__(self, layers):
        self.layers = layers
    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return x

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    W = rng.normal(size=(8, 8))
    eng = TinyInferenceEngine([Linear(W)])
    print("inference out:", eng.forward(np.ones((1, 8))).shape)
