import numpy as np
class Recommender:
    def __init__(self, k=3, lr=0.01, epochs=50): self.k, self.lr, self.epochs = k, lr, epochs
    def fit(self, R):
        n, m = R.shape
        self.P = np.random.randn(n, self.k) * 0.1; self.Q = np.random.randn(m, self.k) * 0.1
        for _ in range(self.epochs):
            for i in range(n):
                for j in range(m):
                    if np.isnan(R[i, j]): continue
                    err = R[i, j] - self.P[i] @ self.Q[j]
                    self.P[i] += self.lr * err * self.Q[j]; self.Q[j] += self.lr * err * self.P[i]
    def predict(self, i, j): return self.P[i] @ self.Q[j]
if __name__ == "__main__":
    R = np.array([[5, 3, np.nan, 1], [4, np.nan, 4, 4], [1, 1, np.nan, 5]])
    rec = Recommender(); rec.fit(R); print("pred for (0,2):", round(rec.predict(0, 2), 2))
