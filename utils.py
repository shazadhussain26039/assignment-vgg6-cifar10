import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

def set_seed(seed: int = 42):
    """Make experiments deterministic (as far as possible)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_checkpoint(state: dict, ckpt_dir: str = "./checkpoints"):
    """Save the best model checkpoint."""
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, "best_model.pth")
    torch.save(state, path)
    return path

def plot_metrics(history: dict, out_dir: str = "./plots"):
    """
    ``history`` must contain the keys:
        - train_loss, val_loss
        - train_acc,  val_acc
    Two PNG files are created: ``loss.png`` and ``accuracy.png``.
    """
    os.makedirs(out_dir, exist_ok=True)

    # ----- loss -----
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross‑Entropy")
    plt.legend()
    plt.grid(True, ls=":")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss.png"))
    plt.close()

    # ----- accuracy -----
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_acc"], label="train")
    plt.plot(history["val_acc"], label="val")
    plt.title("Top‑1 Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, ls=":")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy.png"))
    plt.close()
