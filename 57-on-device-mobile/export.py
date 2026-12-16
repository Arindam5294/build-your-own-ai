import torch

def main():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 8))
    try:
        torch.onnx.export(m, torch.randn(1, 8), "model.onnx",
                          input_names=["input"], output_names=["output"])
        print("ONNX exported model.onnx")
    except Exception as e:
        print("ONNX unavailable, using TorchScript:", e)
        traced = torch.jit.trace(m, torch.randn(1, 8))
        traced.save("model.pt")
        print("TorchScript saved model.pt")

if __name__ == "__main__":
    main()
