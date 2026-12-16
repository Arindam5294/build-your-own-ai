
"""meg.py - a self-contained reverse-mode autodiff engine over numpy.
Real, tiny, testable. Powers several projects (transformer, GPT-2,
LoRA, distillation, reward model, PPO, VLM, recommender)."""
import numpy as np
def _reduce_to(g, shape):
    g = g.astype(np.float64)
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i in range(len(shape)):
        if shape[i] == 1 and g.shape[i] > 1:
            g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)


class Tensor:
    def __init__(self, data, _children=(), _op="", requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def backward(self):
        topo, seen = [], set()
        def build(t):
            if id(t) not in seen:
                seen.add(id(t))
                for c in t._prev: build(c)
                topo.append(t)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    def _all(self):
        seen, out = set(), []
        def walk(t):
            if id(t) not in seen:
                seen.add(id(t)); out.append(t)
                for c in t._prev: walk(c)
        walk(self); return out

    def zero_grad(self):
        for t in self._all(): t.grad = None

    def __add__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(np.broadcast_to(o, self.data.shape))
        out = Tensor(self.data + o.data, (self, o), "+")
        def bw():
            g = out.grad
            if self.grad is None: self.grad = np.zeros_like(self.data)
            if o.grad is None: o.grad = np.zeros_like(o.data)
            self.grad += _reduce_to(g, self.data.shape)
            o.grad += _reduce_to(g, o.data.shape)
        out._backward = bw; return out

    def __mul__(self, o):
        o = o if isinstance(o, Tensor) else Tensor(np.broadcast_to(o, self.data.shape))
        out = Tensor(self.data * o.data, (self, o), "*")
        def bw():
            g = out.grad
            if self.grad is None: self.grad = np.zeros_like(self.data)
            if o.grad is None: o.grad = np.zeros_like(o.data)
            self.grad += _reduce_to(g * o.data, self.data.shape)
            o.grad += _reduce_to(g * self.data, o.data.shape)
        out._backward = bw; return out

    def __neg__(self):
        out = Tensor(-self.data, (self,), "neg")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            self.grad -= out.grad
        out._backward = bw; return out

    def __sub__(self, o): return self + (-o)
    def __truediv__(self, o): return self * o**-1 if isinstance(o, Tensor) else self * (1.0/o)
    def __pow__(self, e):
        out = Tensor(self.data ** e, (self,), "pow")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            self.grad += out.grad * e * self.data**(e-1)
        out._backward = bw; return out

    def __matmul__(self, o):
        A, B = self.data, o.data
        out = Tensor(A @ B, (self, o), "matmul")
        def bw():
            g = out.grad
            if self.grad is None: self.grad = np.zeros_like(A)
            if o.grad is None: o.grad = np.zeros_like(B)
            an, bn = A.ndim, B.ndim
            if an <= 2 and bn <= 2:
                dA = g @ B.T; dB = A.T @ g
            elif an == 3 and bn == 2:
                dA = g @ B.T
                dB = np.einsum('bmk,bmn->kn', A, g)
            elif an == 3 and bn == 3:
                dA = np.einsum('bmn,bkn->bmk', g, B)
                dB = np.einsum('bmn,bmk->bkn', g, A)
            else:
                raise NotImplementedError("matmul grad rank combo")
            self.grad += dA.reshape(A.shape)
            o.grad += dB.reshape(B.shape)
        out._backward = bw; return out

    def __getitem__(self, idx):
        out = Tensor(self.data[idx], (self,), "getitem")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            np.add.at(self.grad, idx, out.grad)
        out._backward = bw; return out

    def T(self):
        out = Tensor(self.data.T, (self,), "T")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            self.grad += out.grad.T
        out._backward = bw; return out

    def permute(self, *axes):
        out = Tensor(self.data.transpose(*axes), (self,), "permute")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            self.grad += out.grad.transpose(np.argsort(axes))
        out._backward = bw; return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            self.grad += out.grad.reshape(self.data.shape)
        out._backward = bw; return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")
        def bw():
            if self.grad is None: self.grad = np.zeros_like(self.data)
            g = out.grad
            if axis is None:
                gg = np.full_like(self.data, g) if np.ndim(g)==0 else np.broadcast_to(g, self.data.shape)
            else:
                axes = axis if isinstance(axis,(tuple,list)) else (axis,)
                for a in sorted(axes):
                    g = np.expand_dims(g, a)
                gg = np.broadcast_to(g, self.data.shape)
            self.grad += gg
        out._backward = bw; return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0/n)

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op={self._op})"
    def __rmul__(self, o):
        return self * o


def tanh(t):
    d = np.tanh(t.data); out = Tensor(d, (t,), "tanh")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        t.grad += out.grad * (1 - d*d)
    out._backward = bw; return out

def relu(t):
    d = np.maximum(t.data, 0); out = Tensor(d, (t,), "relu")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        t.grad += out.grad * (t.data > 0)
    out._backward = bw; return out

def sigmoid(t):
    d = 1/(1+np.exp(-t.data)); out = Tensor(d, (t,), "sigmoid")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        t.grad += out.grad * d * (1-d)
    out._backward = bw; return out

def softmax(t, axis=-1):
    z = t.data - t.data.max(axis=axis, keepdims=True)
    e = np.exp(z); s = e.sum(axis=axis, keepdims=True)
    d = e/s; out = Tensor(d, (t,), "softmax")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        g = out.grad
        t.grad += d * (g - (g*d).sum(axis=axis, keepdims=True))
    out._backward = bw; return out

def layernorm(t, gamma, beta, eps=1e-5):
    mu = t.data.mean(axis=-1, keepdims=True)
    var = ((t.data - mu)**2).mean(axis=-1, keepdims=True)
    xh = (t.data - mu)/np.sqrt(var+eps)
    out = Tensor(xh*gamma.data + beta.data, (t, gamma, beta), "ln")
    def bw():
        g = out.grad * gamma.data
        n = t.data.shape[-1]
        dx = (n*g - g.sum(-1,keepdims=True) - xh*(g*xh).sum(-1,keepdims=True)) / (n*np.sqrt(var+eps))
        if t.grad is None: t.grad = np.zeros_like(t.data)
        t.grad += dx
        if gamma.grad is None: gamma.grad = np.zeros_like(gamma.data)
        if beta.grad is None: beta.grad = np.zeros_like(beta.data)
        axes = tuple(range(xh.ndim-1))
        gamma.grad += (out.grad*xh).sum(axis=axes)
        beta.grad += out.grad.sum(axis=axes)
    out._backward = bw; return out

def cross_entropy(logits, targets):
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss_data = -logp[np.arange(len(targets)), targets].mean()
    out = Tensor(loss_data, (logits,), "ce")
    def bw():
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(targets)), targets] -= 1
        g = p / len(targets)
        if logits.grad is None: logits.grad = np.zeros_like(logits.data)
        logits.grad += g
    out._backward = bw; return out

def gelu(t):
    x = t.data
    d = 0.5 * x * (1.0 + np.vectorize(__import__("math").erf)(x / np.sqrt(2.0)))
    out = Tensor(d, (t,), "gelu")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        from math import erf, pi, sqrt, exp
        e = np.vectorize(erf)
        x = t.data
        g = 0.5*(1+e(x/sqrt(2))) + x*np.exp(-x*x/2)/sqrt(2*pi)
        t.grad += out.grad * g
    out._backward = bw; return out

def log(t):
    out = Tensor(np.log(t.data), (t,), "log")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        t.grad += out.grad / t.data
    out._backward = bw; return out

def log_softmax(t, axis=-1):
    z = t.data - t.data.max(axis=axis, keepdims=True)
    lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
    d = z - lse
    out = Tensor(d, (t,), "lse")
    def bw():
        if t.grad is None: t.grad = np.zeros_like(t.data)
        g = out.grad
        p = np.exp(d)
        t.grad += g - p * g.sum(axis=axis, keepdims=True)
    out._backward = bw; return out
