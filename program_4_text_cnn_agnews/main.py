"""Program 4: AG News Text Classification with Multi-Kernel 1D CNN & Noise Robustness."""

from __future__ import annotations

import contextlib
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def set_theme() -> None:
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


TOKEN_RE = re.compile(r"[a-z0-9]+")


def split_words(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def inject_typos(text: str, swap_prob: float = 0.15) -> str:
    tokens = text.split()
    corrupted: List[str] = []
    for tok in tokens:
        if len(tok) > 3 and np.random.rand() < swap_prob:
            pos = int(np.random.randint(0, len(tok) - 1))
            tok = tok[:pos] + tok[pos + 1] + tok[pos] + tok[pos + 2 :]
        corrupted.append(tok)
    return " ".join(corrupted)


def encode_corpus(
    split, vocab: Dict[str, int], max_len: int = 60, apply_typos: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs, labels = [], []
    for row in split:
        raw_txt = inject_typos(row["text"]) if apply_typos else row["text"]
        token_ids = [vocab.get(w, 1) for w in split_words(raw_txt)[:max_len]]
        if len(token_ids) < max_len:
            token_ids.extend([0] * (max_len - len(token_ids)))
        seqs.append(token_ids)
        labels.append(int(row["label"]))
    return torch.tensor(seqs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class AvgEmbedClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 64, num_classes: int = 4) -> None:
        super().__init__()
        self.lookup = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        valid = (x != 0).unsqueeze(-1).float()
        summed = (self.lookup(x) * valid).sum(dim=1)
        averaged = summed / valid.sum(dim=1).clamp(min=1.0)
        return self.mlp(averaged)


class MultiFilterTextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 64,
        n_filters: int = 64,
        kernel_sizes: Tuple[int, ...] = (3, 4, 5),
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.lookup = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.branches = nn.ModuleList([nn.Conv1d(emb_dim, n_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(n_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.lookup(x).transpose(1, 2)
        pooled = [F.relu(conv(emb)).max(dim=2).values for conv in self.branches]
        return self.head(self.dropout(torch.cat(pooled, dim=1)))


def measure_accuracy(net: nn.Module, loader: DataLoader, dev: torch.device) -> float:
    net.eval()
    hits, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            hits += (net(xb).argmax(dim=1) == yb).sum().item()
            total += len(yb)
    return hits / total


def fit_text_model(
    net: nn.Module,
    tr_loader: DataLoader,
    clean_loader: DataLoader,
    noisy_loader: DataLoader,
    dev: torch.device,
    epochs: int = 10,
    lr: float = 1e-3,
    token_drop_prob: float = 0.0,
) -> Tuple[List[float], List[float], float]:
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    tr_losses, clean_accs = [], []

    for _ in range(epochs):
        net.train()
        loss_acc, count = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            if token_drop_prob > 0.0:
                mask = (torch.rand_like(xb.float()) < token_drop_prob) & (xb != 0)
                xb = xb.masked_fill(mask, 1)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            loss_acc += loss.item() * len(yb)
            count += len(yb)
        tr_losses.append(loss_acc / count)
        clean_accs.append(measure_accuracy(net, clean_loader, dev))

    noisy_acc = measure_accuracy(net, noisy_loader, dev)
    return tr_losses, clean_accs, noisy_acc


def main() -> None:
    set_theme()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {dev}")

    ds = load_dataset("fancyzhx/ag_news", cache_dir=str(CACHE_DIR / "hf_cache"))
    tr_raw = ds["train"].shuffle(seed=149).select(range(12000))
    te_raw = ds["test"].shuffle(seed=149).select(range(2000))

    freq_counts: Counter = Counter()
    for row in tr_raw:
        freq_counts.update(split_words(row["text"]))

    vocab: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for token, cnt in freq_counts.most_common(12000):
        if cnt >= 2:
            vocab[token] = len(vocab)

    fix_seed(149)
    x_tr, y_tr = encode_corpus(tr_raw, vocab, max_len=60, apply_typos=False)
    x_te, y_te = encode_corpus(te_raw, vocab, max_len=60, apply_typos=False)
    x_te_noisy, _ = encode_corpus(te_raw, vocab, max_len=60, apply_typos=True)

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=128, shuffle=True)
    clean_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=256, shuffle=False)
    noisy_loader = DataLoader(TensorDataset(x_te_noisy, y_te), batch_size=256, shuffle=False)
    print(f"Vocabulary={len(vocab)} | Train={len(x_tr)} | Test={len(x_te)}")

    model_specs: List[Tuple[str, Callable[[], nn.Module], float, str]] = [
        ("Mean-Pool Baseline", lambda: AvgEmbedClassifier(len(vocab)), 0.0, "#1d4ed8"),
        ("Multi-Kernel 1D CNN", lambda: MultiFilterTextCNN(len(vocab)), 0.0, "#d97706"),
        ("Multi-Kernel CNN + Noise Aug", lambda: MultiFilterTextCNN(len(vocab)), 0.15, "#0f766e"),
    ]

    summary: Dict[str, Dict] = {}
    for label, builder, drop_p, color in model_specs:
        fix_seed(149)
        net = builder().to(dev)
        n_params = sum(p.numel() for p in net.parameters())
        losses, accs, noisy_acc = fit_text_model(
            net, tr_loader, clean_loader, noisy_loader, dev, epochs=10, lr=1e-3, token_drop_prob=drop_p
        )
        summary[label] = {
            "losses": losses,
            "accs": accs,
            "clean": accs[-1],
            "noisy": noisy_acc,
            "params": n_params,
            "color": color,
        }
        print(
            f"[{label:<28s}] Params: {n_params:,} | Clean Acc: {accs[-1]:.4f} | Spelling-Error Acc: {noisy_acc:.4f}"
        )

    base_c = summary["Mean-Pool Baseline"]["clean"]
    cnn_c = summary["Multi-Kernel 1D CNN"]["clean"]
    cnn_n = summary["Multi-Kernel 1D CNN"]["noisy"]
    aug_n = summary["Multi-Kernel CNN + Noise Aug"]["noisy"]
    print("\n[Ablation Summary]")
    print(f"  Multi-Kernel CNN vs Mean-Pool (Clean): {(cnn_c - base_c) * 100:+.2f}%")
    print(f"  Noise Aug gain on Spelling Errors    : {(aug_n - cnn_n) * 100:+.2f}%")

    ep_x = np.arange(1, 11)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for label, rec in summary.items():
        ax1.plot(ep_x, rec["losses"], label=label, color=rec["color"], marker="o", markersize=4, linewidth=2.0)
        ax2.plot(ep_x, [a * 100 for a in rec["accs"]], label=label, color=rec["color"], marker="s", markersize=4, linewidth=2.0)

    ax1.set_title("AG News Training Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white")

    ax2.set_title("AG News Clean Test Accuracy (%)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True)
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "agnews_comparison.png", dpi=160)
    plt.close(fig)

    labels = list(summary.keys())
    clean_pct = [summary[k]["clean"] * 100 for k in labels]
    noisy_pct = [summary[k]["noisy"] * 100 for k in labels]
    y_pos = np.arange(len(labels))
    bar_h = 0.34

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    b1 = ax.barh(y_pos + bar_h / 2, clean_pct, height=bar_h, label="Clean Test", color="#1d4ed8")
    b2 = ax.barh(y_pos - bar_h / 2, noisy_pct, height=bar_h, label="Spelling-Error Test", color="#0f766e")
    for bar in list(b1) + list(b2):
        w = bar.get_width()
        ax.text(w + 0.25, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight="bold")
    ax.set_xlim(min(noisy_pct) - 6, 94)
    ax.set_xlabel("Test Accuracy (%)")
    ax.set_title("Ablation: Clean vs Spelling-Error Robustness on AG News", fontweight="bold")
    ax.grid(True, axis="x")
    ax.legend(frameon=True, facecolor="white", loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ablation_bar.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    mirror = LogMirror(OUTPUT_DIR / "output.txt")
    with contextlib.redirect_stdout(mirror):
        main()
    mirror.close()
