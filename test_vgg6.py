import argparse
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

from model_vgg6 import VGG6

def get_test_loader(batch_size: int = 128):
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    )
    tf = transforms.Compose([transforms.ToTensor(), normalize])
    test_set = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=tf
    )
    return DataLoader(test_set, batch_size=batch_size, shuffle=False)

def top1_accuracy(output, target):
    pred = output.argmax(dim=1)
    correct = pred.eq(target).sum().item()
    return correct / target.size(0)

def evaluate(checkpoint_path: str, batch_size: int = 128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load checkpoint to retrieve the activation used during training
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    model = VGG6(activation=cfg["activation"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = get_test_loader(batch_size)

    total = 0
    correct = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)

            correct += pred.eq(y).sum().item()
            total += y.size(0)

            # per‑class stats
            for i in range(y.size(0)):
                label = y[i].item()
                class_total[label] += 1
                if pred[i].item() == label:
                    class_correct[label] += 1

    overall = correct / total
    print(f"Test Top‑1 Accuracy: {overall:.4f}")

    print("\nPer‑class Top‑1 Accuracy:")
    for i in range(10):
        acc = class_correct[i] / class_total[i] if class_total[i] > 0 else 0.0
        print(f"  Class {i}: {acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="./checkpoints/best_model.pth",
        help="Path to the checkpoint saved by train_vgg6.py",
    )
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size for evaluation"
    )
    args = parser.parse_args()
    evaluate(args.checkpoint_path, args.batch_size)
