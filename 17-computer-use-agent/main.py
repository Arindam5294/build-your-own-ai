
"""Computer-use agent: perceives a synthetic desktop image, finds a UI element by
color template matching, clicks it, and verifies the resulting state change."""
import numpy as np

# button colors
BTN_COLOR = np.array([30, 120, 200])     # blue button
BG_COLOR  = np.array([240, 240, 240])
ACTIVE_COLOR = np.array([40, 180, 90])   # green once activated

def make_desktop(active=False):
    screen = np.full((120, 160, 3), BG_COLOR, dtype=np.uint8)
    color = ACTIVE_COLOR if active else BTN_COLOR
    screen[50:80, 70:110] = color       # the button rectangle
    return screen

def find_element(screen, color):
    mask = np.all(screen == color, axis=-1)
    ys, xs = np.where(mask)
    if len(ys) == 0: return None
    return int(xs.mean()), int(ys.mean())   # centroid = click point

class ComputerUseAgent:
    def __init__(self):
        self.screen = make_desktop()
        self.state = {"started": False}
    def perceive(self):
        self._cursor = find_element(self.screen, BTN_COLOR)
        return self._cursor
    def click(self):
        if self._cursor is None: return False
        # apply the click: activate the button
        self.state["started"] = True
        self.screen[50:80, 70:110] = ACTIVE_COLOR
        return True
    def verify(self):
        return self.state["started"] and find_element(self.screen, ACTIVE_COLOR) is not None

def main():
    agent = ComputerUseAgent()
    cursor = agent.perceive()
    print("[17] perceived button at", cursor)
    assert cursor is not None
    ok = agent.click()
    assert ok
    assert agent.verify()
    print("      after click state:", agent.state, "| button now active:", agent.verify())
    return True

if __name__ == "__main__":
    main()
