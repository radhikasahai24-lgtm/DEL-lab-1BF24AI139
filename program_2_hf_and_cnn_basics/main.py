"""Program 2: Hugging Face Hub Inspection, NumPy 2D Conv/Pool & CIFAR-10 Baseline CNN."""

from __future__ import annotations

import contextlib
import random
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from huggingface_hub import ModelCard
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def set_plot_defaults() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
    })


class LogMirror:
    def __init__(self, log_path: Path) -> None:
        self._fp = log_path.open("w", encoding="utf-8")
        self._console = sys.stdout

    def write(self, text: str) -> int:
        self._console.write(text)
        return self._fp.write(text)

    def flush(self) -> None:
        self._console.flush()
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()


def fix_seed(seed: int = 149) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# NumPy 2D Convolution & Max-Pooling Primitives
# ---------------------------------------------------------------------------
def numpy_conv2d(image: np.ndarray, kernel: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    padded = np.pad(image, ((padding, padding), (padding, padding)), mode="constant") if padding > 0 else image
    h_in, w_in = padded.shape
    k_h, k_w = kernel.shape
    h_out = (h_in - k_h) // stride + 1
    w_out = (w_in - k_w) // stride + 1

    output = np.zeros((h_out, w_out), dtype=np.float32)
    for r in range(h_out):
        r0 = r * stride
        for c in range(w_out):
            c0 = c * stride
            region = padded[r0 : r0 + k_h, c0 : c0 + k_w]
            output[r, c] = np.sum(region * kernel)
    return output


def numpy_maxpool2d(fmap: np.ndarray, pool_size: int = 2, stride: int = 2) -> np.ndarray:
    h_in, w_in = fmap.shape
    h_out = (h_in - pool_size) // stride + 1
    w_out = (w_in - pool_size) // stride + 1

    pooled = np.zeros((h_out, w_out), dtype=np.float32)
    for r in range(h_out):
        r0 = r * stride
        for c in range(w_out):
            c0 = c * stride
            pooled[r, c] = np.max(fmap[r0 : r0 + pool_size, c0 : c0 + pool_size])
    return pooled


# ---------------------------------------------------------------------------
# 3-Layer PyTorch CNN for CIFAR-10
# ---------------------------------------------------------------------------
class SimpleCifarCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def run_hf_and_numpy_ops() -> None:
    print("[Hugging Face Hub]")
    cifar_slice = load_dataset("uoft-cs/cifar10", split="train[:100]", cache_dir=str(CACHE_DIR / "hf_cache"))
    print(f"Loaded CIFAR-10 slice: {cifar_slice}")
    print(f"Schema features: {cifar_slice.features}")
    print(f"Record 7 -> label={cifar_slice[7]['label']}, dimensions={cifar_slice[7]['img'].size}")

    card = ModelCard.load("microsoft/resnet-18")
    print("Model Card Retrieved: microsoft/resnet-18")
    print(f"Tags: {card.data.tags}")
    print("Excerpt:")
    print(card.text[:380].strip())

    # Use sample index 7 (horse/different CIFAR image) with horizontal + vertical filters
    gray_img = np.asarray(cifar_slice[7]["img"].convert("L"), dtype=np.float32) / 255.0
    sobel_h3 = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    sobel_h5 = np.array([
        [-2, -2, -4, -2, -2],
        [-1, -1, -2, -1, -1],
        [ 0,  0,  0,  0,  0],
        [ 1,  1,  2,  1,  1],
        [ 2,  2,  4,  2,  2],
    ], dtype=np.float32)

    out_k3_s1_p0 = numpy_conv2d(gray_img, sobel_h3, stride=1, padding=0)
    out_k3_s1_p1 = numpy_conv2d(gray_img, sobel_h3, stride=1, padding=1)
    out_k3_s2_p1 = numpy_conv2d(gray_img, sobel_h3, stride=2, padding=1)
    out_k5_s1_p2 = numpy_conv2d(gray_img, sobel_h5, stride=1, padding=2)
    out_pool = numpy_maxpool2d(np.maximum(0.0, out_k3_s1_p1), pool_size=2, stride=2)

    print("\n[NumPy Conv2D & MaxPool2D Shapes]")
    print(f"  Source image        : {gray_img.shape}")
    print(f"  k=3, s=1, p=0       : {out_k3_s1_p0.shape}")
    print(f"  k=3, s=1, p=1       : {out_k3_s1_p1.shape}")
    print(f"  k=3, s=2, p=1       : {out_k3_s2_p1.shape}")
    print(f"  k=5, s=1, p=2       : {out_k5_s1_p2.shape}")
    print(f"  ReLU + MaxPool(2,2) : {out_pool.shape}")

    panels: List[Tuple[str, np.ndarray, str]] = [
        ("Original Grayscale (32x32)", gray_img, "gray"),
        (f"3x3 Sobel, s=1, p=0 {out_k3_s1_p0.shape}", out_k3_s1_p0, "RdBu_r"),
        (f"3x3 Sobel, s=1, p=1 {out_k3_s1_p1.shape}", out_k3_s1_p1, "RdBu_r"),
        (f"3x3 Sobel, s=2, p=1 {out_k3_s2_p1.shape}", out_k3_s2_p1, "RdBu_r"),
        (f"5x5 Sobel, s=1, p=2 {out_k5_s1_p2.shape}", out_k5_s1_p2, "RdBu_r"),
        (f"ReLU + MaxPool {out_pool.shape}", out_pool, "inferno"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    for ax, (title, arr, cmap) in zip(axes.flat, panels):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Scratch NumPy Convolution & Pooling Exploration (CIFAR-10 Sample #7)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "numpy_conv_pool.png", dpi=160)
    plt.close(fig)


class HFCifar10Wrapper(Dataset):
    def __init__(self, split_name: str, transform=None) -> None:
        self.ds = load_dataset("uoft-cs/cifar10", split=split_name, cache_dir=str(CACHE_DIR / "hf_cache"))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        img = row["img"].convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row["label"])


def run_cifar_cnn() -> None:
    fix_seed(149)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nPyTorch CNN Device: {dev}")

    norm_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    tr_full = HFCifar10Wrapper("train[:10000]", transform=norm_tf)
    te_full = HFCifar10Wrapper("test[:2000]", transform=norm_tf)

    tr_loader = DataLoader(tr_full, batch_size=128, shuffle=True)
    te_loader = DataLoader(te_full, batch_size=256, shuffle=False)

    net = SimpleCifarCNN().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    tr_losses, te_losses, tr_accs, te_accs = [], [], [], []
    for epoch in range(1, 16):
        net.train()
        l_sum, hits, total = 0.0, 0, 0
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            opt.zero_grad()
            logits = net(imgs)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            l_sum += loss.item() * len(labels)
            hits += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
        tr_losses.append(l_sum / total)
        tr_accs.append(hits / total)

        net.eval()
        vl_sum, v_hits, v_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in te_loader:
                imgs, labels = imgs.to(dev), labels.to(dev)
                logits = net(imgs)
                vl_sum += loss_fn(logits, labels).item() * len(labels)
                v_hits += (logits.argmax(1) == labels).sum().item()
                v_total += len(labels)
        te_losses.append(vl_sum / v_total)
        te_accs.append(v_hits / v_total)
        print(
            f"Epoch {epoch:02d} | Train Loss: {tr_losses[-1]:.4f}, Acc: {tr_accs[-1]:.4f} "
            f"| Test Loss: {te_losses[-1]:.4f}, Acc: {te_accs[-1]:.4f}"
        )

    epochs_x = np.arange(1, 16)
    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    ax_l.plot(epochs_x, tr_losses, label="Train Loss", color="#0f766e", marker="o", markersize=4, linewidth=2.0)
    ax_l.plot(epochs_x, te_losses, label="Test Loss", color="#be123c", marker="s", markersize=4, linestyle="--", linewidth=2.0)
    ax_l.set_title("3-Layer CNN Cross-Entropy Loss", fontweight="bold")
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Loss")
    ax_l.grid(True)
    ax_l.legend(frameon=True, facecolor="white")

    ax_a.plot(epochs_x, [a * 100 for a in tr_accs], label="Train Acc", color="#0f766e", marker="o", markersize=4, linewidth=2.0)
    ax_a.plot(epochs_x, [a * 100 for a in te_accs], label="Test Acc", color="#be123c", marker="s", markersize=4, linestyle="--", linewidth=2.0)
    best_ep = int(np.argmax(te_accs)) + 1
    best_acc = max(te_accs) * 100
    ax_a.annotate(
        f"Peak: {best_acc:.2f}% (ep {best_ep})",
        xy=(best_ep, best_acc),
        xytext=(max(2, best_ep - 4), best_acc - 10),
        arrowprops={"arrowstyle": "->", "color": "#334155"},
        fontsize=8.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax_a.set_title("3-Layer CNN Accuracy (%) on CIFAR-10 Subset", fontweight="bold")
    ax_a.set_xlabel("Epoch")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.grid(True)
    ax_a.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cifar10_basic_cnn.png", dpi=160)
    plt.close(fig)


def main() -> None:
    set_plot_defaults()
    run_hf_and_numpy_ops()
    run_cifar_cnn()


if __name__ == "__main__":
    mirror = LogMirror(OUTPUT_DIR / "output.txt")
    with contextlib.redirect_stdout(mirror):
        main()
    mirror.close()
