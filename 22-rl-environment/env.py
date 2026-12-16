import numpy as np
from abc import ABC, abstractmethod

class Environment(ABC):
    @abstractmethod
    def reset(self): ...
    @abstractmethod
    def step(self, action): ...
    @property
    @abstractmethod
    def n_actions(self): ...

class GridWorld(Environment):
    def __init__(self, size=4):
        self.size = size; self.state = (0, 0); self.goal = (size - 1, size - 1)
    def reset(self): self.state = (0, 0); return self.state
    @property
    def n_actions(self): return 4
    def step(self, action):
        r, c = self.state
        moves = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        dr, dc = moves[action]
        self.state = (min(max(r + dr, 0), self.size - 1), min(max(c + dc, 0), self.size - 1))
        done = self.state == self.goal
        reward = 1.0 if done else -0.01
        return self.state, reward, done

if __name__ == "__main__":
    env = GridWorld()
    s = env.reset(); total = 0
    for _ in range(5):
        s, r, done = env.step(0); total += r
    print("gridworld total reward:", total)
