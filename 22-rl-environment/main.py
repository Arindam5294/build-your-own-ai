
"""A real RL environment (GridWorld MDP with obstacles) + tabular Q-learning agent.
Learning is measured by reduction in average steps-to-goal."""
import numpy as np

class GridWorld:
    SIZE=7
    GOAL=(6,6)
    BLOCKED={(2,3),(3,3),(4,3),(5,2)}
    ACTIONS=[(0,1),(0,-1),(1,0),(-1,0)]
    def __init__(self): self.reset()
    def _idx(self, r, c): return r*self.SIZE + c
    def reset(self):
        self.agent=[0,0]; return self._idx(0,0)
    def step(self, a):
        d=self.ACTIONS[a]
        nm=[self.agent[0]+d[0], self.agent[1]+d[1]]
        if 0<=nm[0]<self.SIZE and 0<=nm[1]<self.SIZE and tuple(nm) not in self.BLOCKED:
            self.agent=nm
        done = tuple(self.agent)==self.GOAL
        r = 1.0 if done else -0.04
        return self._idx(*self.agent), r, done

class QLearning:
    def __init__(self, env, alpha=0.5, gamma=0.95, eps=0.3):
        self.env=env; self.alpha=alpha; self.gamma=gamma; self.eps=eps
        self.Q=np.zeros((env.SIZE*env.SIZE,4))
    def choose(self, s, rng):
        if rng.random()<self.eps: return int(rng.integers(0,4))
        return int(np.argmax(self.Q[s]))
    def train(self, episodes=1000, seed=1):
        rng=np.random.default_rng(seed); steps_per=[]
        for ep in range(episodes):
            s=self.env.reset(); done=False; steps=0
            self.eps = max(0.05, 0.3*(1 - ep/episodes))
            while not done and steps<300:
                a=self.choose(s,rng); s2,r,done=self.env.step(a)
                best=np.max(self.Q[s2])
                self.Q[s][a]+=self.alpha*(r+self.gamma*best - self.Q[s][a])
                s=s2; steps+=1
            steps_per.append(steps)
        return steps_per

def main():
    env=GridWorld(); agent=QLearning(env)
    sp=agent.train(episodes=1000)
    first=np.mean(sp[:200]); last=np.mean(sp[-200:])
    print("[22] avg steps first200=%.1f last200=%.1f"%(first,last))
    assert last < first - 3 and last < 60
    # greedy rollout reaches goal
    s=env.reset(); steps=0; done=False
    while steps<200 and not done:
        a=int(np.argmax(agent.Q[s])); s,r,done=env.step(a); steps+=1
    assert done
    return True

if __name__ == "__main__":
    main()
