import torch, torch.nn as nn
class SmallModel(nn.Module):
    def __init__(self): super().__init__(); self.fc = nn.Linear(8, 4)
    def forward(self, x): return self.fc(x)
def main():
    m = SmallModel(); m.eval()
    torch.onnx.export(m, torch.randn(1, 8), "model.onnx", input_names=["input"], output_names=["output"])
    torch.jit.trace(m, torch.randn(1, 8)).save("model.pt")
    print("exported model.onnx + model.pt")
if __name__ == "__main__": main()
