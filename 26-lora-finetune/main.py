
import torch
from lora import LoRALinear, train_lora

def main():
    torch.manual_seed(0)
    X = torch.randn(200, 16)
    W = torch.randn(16, 4)
    b = torch.randn(4)
    y = X @ W + b
    model = LoRALinear(16, 4, r=4)
    losses = train_lora(model, X, y)
    print("final loss", losses[-1])

if __name__ == "__main__":
    main()
