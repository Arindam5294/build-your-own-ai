# Computer-use agent: screenshot -> parse -> click (demo skeleton).
import PIL.Image
import numpy as np

class ComputerUseAgent:
    def __init__(self):
        pass
    def take_screenshot(self, app=None):
        # In real env use pyautogui/mss screenshot; demo returns synthetic
        img = PIL.Image.new("RGB", (800, 600), color=(20, 20, 30))
        return img
    def plan_action(self, img, goal):
        # hook for a VLM to decide click coordinates
        arr = np.array(img)
        # demo: click center
        h, w, _ = arr.shape
        return {"action": "click", "x": w // 2, "y": h // 2}
    def execute(self, action):
        print("SIMULATED", action)

if __name__ == "__main__":
    a = ComputerUseAgent()
    img = a.take_screenshot()
    act = a.plan_action(img, "click the save button")
    a.execute(act)
