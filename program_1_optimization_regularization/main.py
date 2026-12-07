"""Program 1: Gradient Descent Variants, Optimizer Schedules, Regularization & Residual MLPs."""

from __future__ import annotations

import contextlib
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = ["#0f766e", "#d97706", "#be123c", "#1d4ed8", "#7c3aed", "#334155"]


def configure_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.labelcolor": "#1e293b",
        "axes.titlecolor": "#0f172a",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
        "font.size": 10,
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
# Part 1: NumPy Gradient Descent Variants on Synthetic Linear Data
# ---------------------------------------------------------------------------
def optimize_linear_gd(
    features: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    step_size: float,
    num_epochs: int = 45,
) -> Tuple[List[float], np.ndarray, float]:
    n_samples, n_dims = features.shape
    weights = np.zeros(n_dims, dtype=np.float64)
    bias = 0.0
    mse_curve: List[float] = []

    for _ in range(num_epochs):
        order = np.random.permutation(n_samples)
        x_shuf, y_shuf = features[order], targets[order]
        for start in range(0, n_samples, batch_size):
            xb = x_shuf[start : start + batch_size]
            yb = y_shuf[start : start + batch_size]
            residual = (xb @ weights + bias) - yb
            scale = 2.0 / len(xb)
            weights -= step_size * scale * (xb.T @ residual)
            bias -= step_size * scale * float(np.sum(residual))
        full_err = (features @ weights + bias) - targets
        mse_curve.append(float(np.mean(full_err ** 2)))
    return mse_curve, weights, bias


def part1_gradient_descent() -> None:
    fix_seed(149)
    x_data = np.random.randn(240, 3)
    true_w = np.array([2.1, -1.4, 0.95])
    y_data = x_data @ true_w + 0.85 + 0.2 * np.random.randn(240)

    variants = [
        ("Full-Batch GD (bs=240)", len(x_data), 0.05, "-", "o"),
        ("Stochastic GD (bs=1)", 1, 0.01, ":", "^"),
        ("Mini-Batch GD (bs=32)", 32, 0.05, "--", "s"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    summary = []
    for idx, (label, bs, lr, ls, mk) in enumerate(variants):
        losses, _, _ = optimize_linear_gd(x_data, y_data, batch_size=bs, step_size=lr, num_epochs=45)
        summary.append(f"{label.split(' ')[0]}={losses[-1]:.5f}")
        ax.plot(
            losses,
            label=f"{label} (final {losses[-1]:.4f})",
            color=PALETTE[idx],
            linestyle=ls,
            marker=mk,
            markevery=5,
            linewidth=2.0,
            markersize=5,
        )

    print(f"[GD Variants] Final MSE -> {', '.join(summary)}")
    ax.set_title("Linear Regression Convergence Across Gradient Descent Variants", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gd_variants.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Shared MLP Models & Training Loop
# ---------------------------------------------------------------------------
class FeedForwardNet(nn.Module):
    def __init__(self, width: int = 256, num_hidden: int = 3, drop_p: float = 0.0) -> None:
        super().__init__()
        blocks: List[nn.Module] = [nn.Flatten(), nn.Linear(784, width), nn.ReLU()]
        if drop_p > 0.0:
            blocks.append(nn.Dropout(drop_p))
        for _ in range(num_hidden - 1):
            blocks.extend([nn.Linear(width, width), nn.ReLU()])
            if drop_p > 0.0:
                blocks.append(nn.Dropout(drop_p))
        blocks.append(nn.Linear(width, 10))
        self.backbone = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class SkipUnit(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.proj(x))


class ResidualFeedForward(nn.Module):
    def __init__(self, width: int = 256, num_blocks: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Flatten(), nn.Linear(784, width), nn.ReLU())
        self.stages = nn.Sequential(*[SkipUnit(width) for _ in range(num_blocks)])
        self.classifier = nn.Linear(width, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.stages(self.stem(x)))


def eval_classifier(
    net: nn.Module, loader: DataLoader, dev: torch.device
) -> Tuple[float, float]:
    net.eval()
    criterion = nn.CrossEntropyLoss()
    loss_acc, hits, count = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            logits = net(imgs)
            loss_acc += criterion(logits, labels).item() * len(labels)
            hits += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)
    return loss_acc / count, hits / count


def fit_classifier(
    net: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    opt: torch.optim.Optimizer,
    dev: torch.device,
    sched: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    max_epochs: int = 15,
    early_stop_patience: Optional[int] = None,
) -> Dict[str, List[float]]:
    criterion = nn.CrossEntropyLoss()
    logs: Dict[str, List[float]] = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}
    best_loss = float("inf")
    best_weights = None
    stagnant = 0

    for ep in range(max_epochs):
        net.train()
        ep_loss, hits, total = 0.0, 0, 0
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            opt.zero_grad()
            logits = net(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(labels)
            hits += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)

        if sched is not None:
            sched.step()

        va_loss, va_acc = eval_classifier(net, va_loader, dev)
        logs["tr_loss"].append(ep_loss / total)
        logs["tr_acc"].append(hits / total)
        logs["va_loss"].append(va_loss)
        logs["va_acc"].append(va_acc)

        if early_stop_patience is not None:
            if va_loss < best_loss - 1e-4:
                best_loss = va_loss
                best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stagnant = 0
            else:
                stagnant += 1
                if stagnant >= early_stop_patience:
                    print(f"  -> Early stop activated at epoch {ep + 1}")
                    break

    if best_weights is not None:
        net.load_state_dict({k: v.to(dev) for k, v in best_weights.items()})
    return logs


def main() -> None:
    configure_plot_style()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {dev}")

    # 1. Gradient Descent Variants
    part1_gradient_descent()

    # Load Fashion-MNIST
    std_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    ds_train = datasets.FashionMNIST(root=CACHE_DIR, train=True, download=True, transform=std_tf)
    ds_test = datasets.FashionMNIST(root=CACHE_DIR, train=False, download=True, transform=std_tf)

    fix_seed(149)
    tr_indices = torch.randperm(len(ds_train))[:6000]
    va_indices = torch.randperm(len(ds_test))[:2000]
    tr_loader = DataLoader(Subset(ds_train, tr_indices), batch_size=128, shuffle=True)
    va_loader = DataLoader(Subset(ds_test, va_indices), batch_size=256, shuffle=False)

    # 2. Optimizers + LR Schedules
    opt_specs: List[Tuple[str, Callable[[nn.Module], torch.optim.Optimizer], bool]] = [
        ("SGD+Nesterov (Const)", lambda m: torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.9, nesterov=True), False),
        ("SGD+Nesterov (StepLR)", lambda m: torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.9, nesterov=True), True),
        ("RMSprop (Const)", lambda m: torch.optim.RMSprop(m.parameters(), lr=1e-3), False),
        ("RMSprop (StepLR)", lambda m: torch.optim.RMSprop(m.parameters(), lr=1e-3), True),
        ("Adam (Const)", lambda m: torch.optim.Adam(m.parameters(), lr=1e-3), False),
        ("Adam (StepLR)", lambda m: torch.optim.Adam(m.parameters(), lr=1e-3), True),
    ]

    opt_logs = {}
    for label, make_opt, use_step in opt_specs:
        fix_seed(149)
        net = FeedForwardNet(width=256, num_hidden=2).to(dev)
        opt = make_opt(net)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5) if use_step else None
        hist = fit_classifier(net, tr_loader, va_loader, opt, dev, sched=sched, max_epochs=15)
        opt_logs[label] = hist
        print(f"[Optimizer] {label:<24s} | Val Acc: {hist['va_acc'][-1]:.4f} | Val Loss: {hist['va_loss'][-1]:.4f}")

    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for idx, (label, hist) in enumerate(opt_logs.items()):
        color = PALETTE[idx // 2]
        style = "-" if "StepLR" in label else "--"
        ax_l.plot(hist["tr_loss"], label=label, color=color, linestyle=style, linewidth=1.9)
        ax_a.plot([v * 100 for v in hist["va_acc"]], label=label, color=color, linestyle=style, linewidth=1.9)

    ax_l.set_title("Training Loss Across Optimizers & LR Schedules", fontweight="bold")
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Cross-Entropy Loss")
    ax_l.grid(True)
    ax_l.legend(fontsize=8, frameon=True, facecolor="white")

    ax_a.set_title("Validation Accuracy (%) Across Optimizers", fontweight="bold")
    ax_a.set_xlabel("Epoch")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.grid(True)
    ax_a.legend(fontsize=8, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "optimizers_lr.png", dpi=160)
    plt.close(fig)

    # 3. Overfitting, Regularization, Augmentation & Early Stopping
    fix_seed(149)
    mini_idx = torch.randperm(len(ds_train))[:1200]
    aug_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=8, translate=(0.06, 0.06)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds_train_aug = datasets.FashionMNIST(root=CACHE_DIR, train=True, download=False, transform=aug_tf)
    mini_loader = DataLoader(Subset(ds_train, mini_idx), batch_size=64, shuffle=True)
    mini_aug_loader = DataLoader(Subset(ds_train_aug, mini_idx), batch_size=64, shuffle=True)

    reg_experiments = [
        ("Unregularized Baseline", mini_loader, 0.0, 0.0, None),
        ("Dropout (p=0.4)", mini_loader, 0.4, 0.0, None),
        ("L2 Weight Decay (5e-3)", mini_loader, 0.0, 5e-3, None),
        ("Geometric Augmentation", mini_aug_loader, 0.0, 0.0, None),
        ("Combined + EarlyStop", mini_aug_loader, 0.3, 1e-3, 5),
    ]

    reg_logs = {}
    for label, loader, drop_p, wd, pat in reg_experiments:
        fix_seed(149)
        net = FeedForwardNet(width=512, num_hidden=3, drop_p=drop_p).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
        hist = fit_classifier(net, loader, va_loader, opt, dev, max_epochs=30, early_stop_patience=pat)
        _, final_acc = eval_classifier(net, va_loader, dev)
        reg_logs[label] = hist
        print(
            f"[Regularization] {label:<24s} | Ep={len(hist['va_loss']):2d} "
            f"| Train Acc={hist['tr_acc'][-1]:.4f} | Val Acc={final_acc:.4f}"
        )

    fig, (ax_tr, ax_va) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for idx, (label, hist) in enumerate(reg_logs.items()):
        c = PALETTE[idx % len(PALETTE)]
        ax_tr.plot(hist["tr_loss"], label=label, color=c, linewidth=1.9, linestyle="-.")
        ax_va.plot(hist["va_loss"], label=label, color=c, linewidth=2.0, marker="o", markevery=4, markersize=4)

    ax_tr.set_title("Small-Subset Training Loss (1,200 Samples)", fontweight="bold")
    ax_tr.set_xlabel("Epoch")
    ax_tr.set_ylabel("Training Loss")
    ax_tr.grid(True)
    ax_tr.legend(fontsize=8, frameon=True, facecolor="white")

    ax_va.set_title("Validation Loss: Regularization & Early Stopping", fontweight="bold")
    ax_va.set_xlabel("Epoch")
    ax_va.set_ylabel("Validation Loss")
    ax_va.grid(True)
    ax_va.legend(fontsize=8, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "regularization_early_stopping.png", dpi=160)
    plt.close(fig)

    # 4. Plain Deep MLP vs Residual MLP
    fix_seed(149)
    plain_net = FeedForwardNet(width=256, num_hidden=7).to(dev)
    hist_plain = fit_classifier(
        plain_net, tr_loader, va_loader, torch.optim.Adam(plain_net.parameters(), lr=1e-3), dev, max_epochs=20
    )

    fix_seed(149)
    res_net = ResidualFeedForward(width=256, num_blocks=3).to(dev)
    hist_res = fit_classifier(
        res_net, tr_loader, va_loader, torch.optim.Adam(res_net.parameters(), lr=1e-3), dev, max_epochs=20
    )

    print(
        f"[Plain vs Residual MLP] Plain Val Acc={hist_plain['va_acc'][-1]:.4f} "
        f"| Residual Val Acc={hist_res['va_acc'][-1]:.4f}"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(hist_plain["tr_loss"], label="Plain MLP (7 hidden)", color=PALETTE[2], linestyle="--", linewidth=2.0)
    ax1.plot(hist_res["tr_loss"], label="Residual MLP (3 skip blocks)", color=PALETTE[0], linewidth=2.2)
    ax1.set_title("Deep MLP Training Loss Comparison", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.grid(True)
    ax1.legend(frameon=True, facecolor="white")

    ax2.plot([v * 100 for v in hist_plain["va_acc"]], label="Plain MLP (Val)", color=PALETTE[2], linestyle="--", marker="x", markevery=3)
    ax2.plot([v * 100 for v in hist_res["va_acc"]], label="Residual MLP (Val)", color=PALETTE[0], marker="o", markevery=3, linewidth=2.2)
    ax2.set_title("Deep MLP Validation Accuracy (%)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "plain_vs_residual_mlp.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    mirror = LogMirror(OUTPUT_DIR / "output.txt")
    with contextlib.redirect_stdout(mirror):
        main()
    mirror.close()
