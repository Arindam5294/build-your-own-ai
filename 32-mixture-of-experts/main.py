
import torch
from moe import GatedMoE

def main():
    m = GatedMoE()
    x = torch.randn(2, 8, 32)
    y, routes = m(x)
    print("out", tuple(y.shape), "routes", tuple(routes.shape))

if __name__ == "__main__":
    main()
