"""Program 3: Plain vs Residual CNNs, ResNet-18 Transfer Learning, Feature Maps & Grad-CAM."""

from __future__ import annotations

import contextlib
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Type

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def init_theme() -> None:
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
        res = self._fp.write(text)
        self._fp.flush()
        return res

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
# Part 1: Plain vs Residual Convolutional Architectures
# ---------------------------------------------------------------------------
class ConvBlockPlain(nn.Module):
    def __init__(self, channels: int, batch_norm: bool = True) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(channels, channels, 3, padding=1, bias=not batch_norm)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=not batch_norm))
        if batch_norm:
            layers.append(nn.BatchNorm2d(channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.block(x))


class ConvBlockResidual(nn.Module):
    def __init__(self, channels: int, batch_norm: bool = True) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(channels, channels, 3, padding=1, bias=not batch_norm)]
        if batch_norm:
            layers.append(nn.BatchNorm2d(channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=not batch_norm))
        if batch_norm:
            layers.append(nn.BatchNorm2d(channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.block(x) + x)


class CompactVisionNet(nn.Module):
    def __init__(self, block_type: Type[nn.Module], batch_norm: bool = True) -> None:
        super().__init__()
        stem: List[nn.Module] = [nn.Conv2d(3, 32, 3, padding=1, bias=not batch_norm)]
        if batch_norm:
            stem.append(nn.BatchNorm2d(32))
        stem.append(nn.ReLU(inplace=True))
        self.stem = nn.Sequential(*stem)

        self.stage1 = nn.Sequential(block_type(32, batch_norm), block_type(32, batch_norm))

        down: List[nn.Module] = [nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=not batch_norm)]
        if batch_norm:
            down.append(nn.BatchNorm2d(64))
        down.append(nn.ReLU(inplace=True))
        self.down = nn.Sequential(*down)

        self.stage2 = nn.Sequential(block_type(64, batch_norm), block_type(64, batch_norm))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(self.stem(x))
        x = self.stage2(self.down(x))
        return self.head(self.pool(x).flatten(1))


def train_and_track(
    net: nn.Module,
    tr_loader: DataLoader,
    te_loader: DataLoader,
    dev: torch.device,
    epochs: int = 12,
    lr: float = 1e-3,
) -> Tuple[List[float], List[float]]:
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    losses, accs = [], []

    for _ in range(epochs):
        net.train()
        total_loss, total_n = 0.0, 0
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            opt.zero_grad()
            loss = loss_fn(net(imgs), labels)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(labels)
            total_n += len(labels)
        losses.append(total_loss / total_n)

        net.eval()
        hits, count = 0, 0
        with torch.no_grad():
            for imgs, labels in te_loader:
                imgs, labels = imgs.to(dev), labels.to(dev)
                hits += (net(imgs).argmax(dim=1) == labels).sum().item()
                count += len(labels)
        accs.append(hits / count)
    return losses, accs


# ---------------------------------------------------------------------------
# Part 2: ResNet-18 Transfer Learning
# ---------------------------------------------------------------------------
def build_resnet18_transfer(dev: torch.device, unfreeze_layer4: bool = False) -> nn.Module:
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in net.parameters():
        param.requires_grad = False
    if unfreeze_layer4:
        for param in net.layer4.parameters():
            param.requires_grad = True
    net.fc = nn.Linear(net.fc.in_features, 10)
    return net.to(dev)


def fit_transfer(
    net: nn.Module,
    tr_loader: DataLoader,
    te_loader: DataLoader,
    dev: torch.device,
    lr: float,
    epochs: int = 6,
) -> List[float]:
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    accs: List[float] = []
    for _ in range(epochs):
        net.train()
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            opt.zero_grad()
            loss_fn(net(imgs), labels).backward()
            opt.step()
        net.eval()
        hits, count = 0, 0
        with torch.no_grad():
            for imgs, labels in te_loader:
                imgs, labels = imgs.to(dev), labels.to(dev)
                hits += (net(imgs).argmax(dim=1) == labels).sum().item()
                count += len(labels)
        accs.append(hits / count)
    return accs


class HFCifar10Dataset(Dataset):
    def __init__(self, split_str: str, transform=None) -> None:
        ds = load_dataset("uoft-cs/cifar10", split=split_str, cache_dir=str(CACHE_DIR / "hf_cache"))
        self.classes = ds.features["label"].names
        self.samples = [(row["img"].convert("RGB"), int(row["label"])) for row in ds]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img, lbl = self.samples[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, lbl


def main() -> None:
    init_theme()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {dev}")

    cifar_stats = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    tf_plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*cifar_stats)])
    tf_aug = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*cifar_stats),
    ])

    ds_tr_plain = HFCifar10Dataset("train[:8000]", transform=tf_plain)
    ds_tr_aug = HFCifar10Dataset("train[:8000]", transform=tf_aug)
    ds_te = HFCifar10Dataset("test[:2000]", transform=tf_plain)

    loader_plain = DataLoader(ds_tr_plain, batch_size=128, shuffle=True)
    loader_aug = DataLoader(ds_tr_aug, batch_size=128, shuffle=True)
    loader_test = DataLoader(ds_te, batch_size=256, shuffle=False)

    experiments = [
        ("Plain CNN (No BN, No Aug)", ConvBlockPlain, False, loader_plain, "#be123c", "--"),
        ("Plain CNN (BN + Aug)", ConvBlockPlain, True, loader_aug, "#d97706", "-."),
        ("Residual CNN (BN + Aug)", ConvBlockResidual, True, loader_aug, "#0f766e", "-"),
    ]

    cnn_curves: Dict[str, Tuple[List[float], List[float], str, str]] = {}
    for label, blk_cls, use_bn, loader, col, ls in experiments:
        fix_seed(149)
        net = CompactVisionNet(blk_cls, batch_norm=use_bn).to(dev)
        tr_loss, te_acc = train_and_track(net, loader, loader_test, dev, epochs=12)
        cnn_curves[label] = (tr_loss, te_acc, col, ls)
        print(f"[{label}] Final Test Acc: {te_acc[-1]:.4f}")

    ep_x = np.arange(1, 13)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for label, (tr_loss, te_acc, col, ls) in cnn_curves.items():
        ax1.plot(ep_x, tr_loss, label=label, color=col, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)
        ax2.plot(ep_x, [a * 100 for a in te_acc], label=label, color=col, linestyle=ls, linewidth=2.0, marker="s", markersize=3.5)

    ax1.set_title("Plain vs Residual CNN Training Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white")

    ax2.set_title("Plain vs Residual CNN Test Accuracy (%)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True)
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "plain_vs_residual_cnn.png", dpi=160)
    plt.close(fig)

    # Part 2: ResNet-18 Transfer Learning
    imnet_stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    tf_pt_tr = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*imnet_stats),
    ])
    tf_pt_te = transforms.Compose([
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(*imnet_stats),
    ])
    pt_tr_ds = HFCifar10Dataset("train[:4000]", transform=tf_pt_tr)
    pt_te_ds = HFCifar10Dataset("test[:1000]", transform=tf_pt_te)
    pt_tr_loader = DataLoader(pt_tr_ds, batch_size=64, shuffle=True)
    pt_te_loader = DataLoader(pt_te_ds, batch_size=128, shuffle=False)

    fix_seed(149)
    frozen_net = build_resnet18_transfer(dev, unfreeze_layer4=False)
    frozen_accs = fit_transfer(frozen_net, pt_tr_loader, pt_te_loader, dev, lr=1e-3, epochs=6)
    print(f"[Transfer Learning] Frozen Feature Extraction Final Acc: {frozen_accs[-1]:.4f}")

    fix_seed(149)
    finetune_net = build_resnet18_transfer(dev, unfreeze_layer4=True)
    finetune_accs = fit_transfer(finetune_net, pt_tr_loader, pt_te_loader, dev, lr=3e-4, epochs=6)
    print(f"[Transfer Learning] Partial Fine-Tuning Final Acc: {finetune_accs[-1]:.4f}")

    ep_pt = np.arange(1, 7)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(ep_pt, [a * 100 for a in frozen_accs], marker="o", color="#1d4ed8", linewidth=2.2, label="Frozen Backbone (FC Only)")
    ax.plot(ep_pt, [a * 100 for a in finetune_accs], marker="D", color="#0f766e", linewidth=2.2, label="Partial Fine-Tune (Layer 4 + FC)")
    for x_v, y_fr, y_ft in zip(ep_pt, frozen_accs, finetune_accs):
        ax.text(x_v, y_fr * 100 - 2.3, f"{y_fr*100:.1f}%", ha="center", fontsize=8, color="#1d4ed8")
        ax.text(x_v, y_ft * 100 + 1.1, f"{y_ft*100:.1f}%", ha="center", fontsize=8, color="#0f766e")
    ax.set_title("ResNet-18 Transfer Learning on CIFAR-10 Subset", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(55, 92)
    ax.grid(True)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "transfer_learning.png", dpi=160)
    plt.close(fig)

    # Part 3: Feature Maps & Grad-CAM on fresh CIFAR-10 sample indices
    class_names = pt_te_ds.classes
    sample_indices = [1, 5, 9, 14]
    selected = [pt_te_ds[i] for i in sample_indices]

    hook_cache: Dict[str, torch.Tensor] = {}
    target_mod = finetune_net.layer4[-1]

    def on_forward(_mod, _inp, out):
        hook_cache["act"] = out

    def on_backward(_mod, _grad_in, grad_out):
        hook_cache["grad"] = grad_out[0]

    h_fwd = target_mod.register_forward_hook(on_forward)
    h_bwd = target_mod.register_full_backward_hook(on_backward)

    finetune_net.eval()
    probe_img = selected[1][0].unsqueeze(0).to(dev)
    with torch.no_grad():
        _ = finetune_net(probe_img)
    fmap_tensor = hook_cache["act"][0].detach().cpu().numpy()

    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2))
    for ch_idx, ax in enumerate(axes.flat):
        ax.imshow(fmap_tensor[ch_idx * 4], cmap="magma")
        ax.set_title(f"Filter Map #{ch_idx * 4}", fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"ResNet-18 Layer 4 Activation Maps (Test Sample #{sample_indices[1]})", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_maps.png", dpi=160)
    plt.close(fig)

    mean_rgb = np.array([0.485, 0.456, 0.406])
    std_rgb = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.6))
    for col, (img_t, true_lbl) in enumerate(selected):
        inp = img_t.unsqueeze(0).to(dev)
        finetune_net.zero_grad()
        logits = finetune_net(inp)
        pred_lbl = int(logits.argmax(dim=1).item())
        logits[0, pred_lbl].backward()

        act = hook_cache["act"][0].detach()
        grad = hook_cache["grad"][0].detach()
        alpha = grad.mean(dim=(1, 2), keepdim=True)
        heatmap = F.relu((alpha * act).sum(dim=0)).cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        cam_resized = F.interpolate(
            torch.tensor(heatmap).unsqueeze(0).unsqueeze(0),
            size=(96, 96),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()

        rgb = np.clip(img_t.permute(1, 2, 0).numpy() * std_rgb + mean_rgb, 0.0, 1.0)

        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"Ground Truth: {class_names[true_lbl]}", fontsize=9.5, fontweight="bold")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        axes[1, col].imshow(rgb)
        axes[1, col].imshow(cam_resized, cmap="inferno", alpha=0.48)
        axes[1, col].set_title(f"Grad-CAM Pred: {class_names[pred_lbl]}", fontsize=9.5, fontweight="bold")
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    h_fwd.remove()
    h_bwd.remove()
    fig.suptitle("Grad-CAM Spatial Attribution Across CIFAR-10 Test Samples", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gradcam.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    mirror = LogMirror(OUTPUT_DIR / "output.txt")
    with contextlib.redirect_stdout(mirror):
        main()
    mirror.close()
