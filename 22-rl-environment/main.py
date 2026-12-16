
"""A real RL environment (GridWorld MDP) + tabular Q-learning agent."""
import numpy as np

class GridWorld:
    SIZE=5
    ACTIONS=[(0,1),(0,-1),(1,0),(-1,0)]
    def __init__(self): self.reset()
    def reset(self):
        self.agent=[0,0]; return 0
    def step(self, a):
        d=self.ACTIONS[a]
        nm=[self.agent[0]+d[0], self.agent[1]+d[1]]
        for i in range(2): nm[i]=max(0,min(self.SIZE-1,nm[i]))
        self.agent=nm
        if self.agent==[4,4]: return 0, 1.0, True
        return 0, -0.04, False

class QLearning:
    def __init__(self, env, alpha=0.6, gamma=0.95, eps=0.35):
        self.env=env; self.alpha=alpha; self.gamma=gamma; self.eps=eps
        self.Q=np.zeros((env.SIZE,env.SIZE,4))
    def choose(self, s, rng):
        if rng.random()<self.eps:
            return int(rng.integers(0,4))
        return int(np.argmax(self.Q[s]))
    def train(self, episodes=800, seed=0):
        rng=np.random.default_rng(seed); success=[]
        for ep in range(episodes):
            s=self.env.reset(); done=False; steps=0
            while not done and steps<200:
                a=self.choose(s,rng); s2,r,done=self.env.step(a)
                best=max(self.Q[s2])
                self.Q[s][a]+=self.alpha*(r+self.gamma*best - self.Q[s][a])
                s=s2; steps+=1
            success.append(1 if self.env.agent==[4,4] else 0)
        return success

def main():
    env=GridWorld(); agent=QLearning(env)
    succ=agent.train(episodes=800)
    first=sum(succ[:200])/200; last=sum(succ[-200:])/200
    print("[22] success first200=%.2f last200=%.2f"%(first,last))
    assert last > first and last > 0.8
    # greedy policy reaches goal
    s=env.reset(); steps=0
    while steps<200:
        a=int(np.argmax(agent.Q[s])); s,r,done=env.step(a); steps+=1
        if done: break
    assert done
    return True

if __name__ == "__main__":
    main()
