import argparse
import os
import wandb
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from model_vgg6 import VGG6
from utils import set_seed, save_checkpoint, plot_metrics

# --------------------------------------------------------------
def get_data_loaders(batch_size: int, num_workers: int = 4):
    """CIFAR‑10 loaders with the augmentations required by Q1a."""
    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2470, 0.2435, 0.2616],
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_tf
    )
    val_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_tf
    )
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader

# --------------------------------------------------------------
def get_optimizer(name: str, model: nn.Module, lr: float,
                  momentum: float = 0.9, weight_decay: float = 5e-4):
    name = name.lower()
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr,
                         momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return optim.Adam(model.parameters(), lr=lr,
                          weight_decay=weight_decay)
    if name == "rmsprop":
        return optim.RMSprop(model.parameters(), lr=lr,
                             momentum=momentum, weight_decay=weight_decay)
    if name == "nadam":
        return optim.NAdam(model.parameters(), lr=lr,
                              weight_decay=weight_decay)
    if name == "adadelta":
        return optim.Adadelta(model.parameters(), lr=lr,
                              weight_decay=weight_decay)
    if name == "adagrad":
        return optim.Adagrad(model.parameters(), lr=lr,
                             weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")

# --------------------------------------------------------------
def accuracy(output, target):
    """Top‑1 accuracy."""
    pred = output.argmax(dim=1)
    correct = pred.eq(target).sum().item()
    return correct / target.size(0)

# --------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        running_acc += accuracy(logits, y) * x.size(0)
        total += x.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_acc / total
    return epoch_loss, epoch_acc

# --------------------------------------------------------------
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            running_loss += loss.item() * x.size(0)
            running_acc += accuracy(logits, y) * x.size(0)
            total += x.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_acc / total
    return epoch_loss, epoch_acc

# --------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train VGG‑6 on CIFAR‑10")
    parser.add_argument("--activation", type=str, default="relu",
                        help="relu | sigmoid | tanh | silu | gelu | leaky_relu")
    parser.add_argument("--optimizer", type=str, default="sgd",
                        help="sgd | adam | rmsprop | nadam | adadelta | adagrad")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable wandb logging (useful for quick local tests)")
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VGG6(activation=args.activation).to(device)

    train_loader, val_loader = get_data_loaders(args.batch_size)

    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(
        args.optimizer, model, args.lr, args.momentum, args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ----------------------------------------------------------
    # W&B init
    if not args.no_wandb:
        wandb.init(
            project="vgg6-cifar10",
            config=vars(args),
            name=f"{args.activation}_{args.optimizer}_bs{args.batch_size}",
        )
        wandb.watch(model, log="all")

    # ----------------------------------------------------------
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step()

        # Log to wandb
        if not args.no_wandb:
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                }
            )

        # Keep best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": vars(args),
            }
            # Save to disk (also uploaded to wandb later)
            ckpt_path = save_checkpoint(best_state)

        # Update history for PNG plots
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d} | "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f}"
        )

    # ----------------------------------------------------------
    # Final plots (PNG) and optional wandb upload
    plot_metrics(history)

    if not args.no_wandb:
        # Attach PNGs and final checkpoint as W&B artifacts
        artifact = wandb.Artifact("vgg6-results", type="model")
        artifact.add_file(ckpt_path)
        artifact.add_file("./plots/loss.png")
        artifact.add_file("./plots/accuracy.png")
        wandb.log_artifact(artifact)

        wandb.finish()

if __name__ == "__main__":
    main()
