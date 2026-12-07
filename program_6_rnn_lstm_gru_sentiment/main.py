"""Program 6: SimpleRNN vs LSTM vs GRU, Gradient Clipping & Masked SST-2 Sentiment Classification."""

from __future__ import annotations

import contextlib
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
from torch.utils.data import DataLoader, Dataset, TensorDataset

disable_progress_bar()

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def init_plot_theme() -> None:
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
# Part 1: Synthetic Long-Range Memory Benchmark
# ---------------------------------------------------------------------------
def generate_memory_sequences(n_samples: int = 2000, seq_len: int = 30, n_classes: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    x = torch.zeros(n_samples, seq_len, n_classes + 1)
    y = torch.randint(0, n_classes, (n_samples,))
    for idx in range(n_samples):
        x[idx, 0, y[idx]] = 1.0
        x[idx, 1:, :n_classes] = 0.05 * torch.randn(seq_len - 1, n_classes)
        x[idx, 1:, n_classes] = 1.0
    return x, y


class RecurrentSeqHead(nn.Module):
    def __init__(self, cell_name: str, in_dim: int = 5, hid_dim: int = 48, n_classes: int = 4) -> None:
        super().__init__()
        cell_map = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
        self.core = cell_map[cell_name](in_dim, hid_dim, batch_first=True)
        self.proj = nn.Linear(hid_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.core(x)
        return self.proj(out[:, -1, :])


def run_memory_benchmark(dev: torch.device) -> DataLoader:
    fix_seed(149)
    x_tr, y_tr = generate_memory_sequences(2000, seq_len=30, n_classes=4)
    x_te, y_te = generate_memory_sequences(500, seq_len=30, n_classes=4)
    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    te_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=128)

    styles = [
        ("SimpleRNN", "#be123c", "--"),
        ("LSTM", "#1d4ed8", "-."),
        ("GRU", "#0f766e", "-"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    epochs_x = np.arange(1, 31)
    for cell_name, color, ls in styles:
        fix_seed(149)
        net = RecurrentSeqHead(cell_name).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        loss_fn = nn.CrossEntropyLoss()
        accs: List[float] = []
        for _ in range(30):
            net.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss_fn(net(xb), yb).backward()
                opt.step()
            net.eval()
            hits, total = 0, 0
            with torch.no_grad():
                for xb, yb in te_loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    hits += (net(xb).argmax(1) == yb).sum().item()
                    total += len(yb)
            accs.append(hits / total)
        print(f"[Synthetic Memory T=30] {cell_name:<10s} Final Acc: {accs[-1]:.4f}")
        ax.plot(epochs_x, [a * 100 for a in accs], label=f"{cell_name} ({accs[-1]*100:.1f}%)", color=color, linestyle=ls, linewidth=2.1, marker="o", markevery=4, markersize=4)

    ax.set_title("Synthetic Memory Benchmark (T=30): SimpleRNN vs LSTM vs GRU", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "synthetic_memory.png", dpi=160)
    plt.close(fig)
    return tr_loader


# ---------------------------------------------------------------------------
# Part 2: Exploding Gradients & Norm Clipping
# ---------------------------------------------------------------------------
def compute_l2_grad_norm(module: nn.Module) -> float:
    sq_sum = 0.0
    for p in module.parameters():
        if p.grad is not None:
            sq_sum += p.grad.data.norm(2).item() ** 2
    return sq_sum ** 0.5


def trace_grad_clipping(tr_loader: DataLoader, dev: torch.device, max_norm: Optional[float]) -> Tuple[List[float], List[float]]:
    fix_seed(149)
    rnn = nn.RNN(5, 64, nonlinearity="relu", batch_first=True).to(dev)
    head = nn.Linear(64, 4).to(dev)
    with torch.no_grad():
        rnn.weight_hh_l0.mul_(5.8)
    all_params = list(rnn.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(all_params, lr=0.05)
    loss_fn = nn.CrossEntropyLoss()

    before, after = [], []
    for _, (xb, yb) in zip(range(30), tr_loader):
        xb, yb = xb.to(dev), yb.to(dev)
        opt.zero_grad()
        out, _ = rnn(xb)
        loss_fn(head(out[:, -1, :]), yb).backward()
        before.append(compute_l2_grad_norm(rnn) + compute_l2_grad_norm(head))
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=max_norm)
        after.append(compute_l2_grad_norm(rnn) + compute_l2_grad_norm(head))
        opt.step()
    return before, after


def run_clipping_demo(tr_loader: DataLoader, dev: torch.device) -> None:
    unclipped_pre, _ = trace_grad_clipping(tr_loader, dev, max_norm=None)
    clipped_pre, clipped_post = trace_grad_clipping(tr_loader, dev, max_norm=1.0)
    finite_unclipped = [v for v in unclipped_pre if np.isfinite(v)]
    print(
        f"\n[Gradient Clipping] Max unclipped norm: {max(finite_unclipped):.3f} "
        f"| Max clipped norm (cap=1.0): {max(clipped_post):.3f}"
    )

    steps_x = np.arange(1, 31)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.plot(steps_x, unclipped_pre, label="Unclipped (Exploding -> NaN)", color="#be123c", marker="X", markersize=8, linewidth=2.1)
    ax.annotate(
        f"Step 1: {finite_unclipped[0]:.2e} (NaN after)",
        xy=(1, finite_unclipped[0]),
        xytext=(3.2, finite_unclipped[0] * 0.2),
        arrowprops={"arrowstyle": "->", "color": "#be123c"},
        fontsize=8.5,
        fontweight="bold",
        color="#be123c",
    )
    ax.plot(steps_x, clipped_pre, label="Pre-Clip Norm (cap=1.0)", color="#d97706", linestyle="--", linewidth=1.9)
    ax.plot(steps_x, clipped_post, label="Post-Clip Norm (capped)", color="#0f766e", linewidth=2.2)
    ax.axhline(1.0, color="#334155", linestyle=":", linewidth=1.2, label="Clip Threshold (1.0)")
    ax.set_yscale("log")
    ax.set_title("ReLU RNN Gradient Norms With & Without Clipping", fontweight="bold")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Gradient L2 Norm (log scale)")
    ax.grid(True)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gradient_norms_clipping.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part 3: Masked Sentiment Classification on SST-2
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[a-z0-9']+")


def tokenize_sentence(txt: str) -> List[str]:
    return WORD_RE.findall(txt.lower())


class SST2SequenceSet(Dataset):
    def __init__(self, split, vocab: Dict[str, int], max_len: int = 50) -> None:
        self.items: List[Tuple[torch.Tensor, int]] = []
        for row in split:
            ids = [vocab.get(tok, 1) for tok in tokenize_sentence(row["sentence"])[:max_len]]
            if not ids:
                ids = [1]
            self.items.append((torch.tensor(ids, dtype=torch.long), int(row["label"])))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.items[idx]


def pad_collate(batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


class MaskedSentimentLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 64,
        hid_dim: int = 64,
        layers: int = 1,
        bidir: bool = False,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            num_layers=layers,
            bidirectional=bidir,
            batch_first=True,
            dropout=0.2 if layers > 1 else 0.0,
        )
        feat_dim = hid_dim * (2 if bidir else 1)
        self.classifier = nn.Linear(feat_dim, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        valid_mask = (x != 0).unsqueeze(-1).float()
        seq_out, _ = self.lstm(self.emb(x))
        pooled = (seq_out * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


def run_sst2_comparison(dev: torch.device) -> None:
    glue_sst2 = load_dataset("nyu-mll/glue", "sst2", cache_dir=str(CACHE_DIR / "hf_cache"))
    tr_raw = glue_sst2["train"].shuffle(seed=149).select(range(8000))
    va_raw = glue_sst2["validation"]

    counts: Counter = Counter()
    for row in tr_raw:
        counts.update(tokenize_sentence(row["sentence"]))

    vocab: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counts.most_common(10000):
        if freq >= 2:
            vocab[tok] = len(vocab)

    tr_loader = DataLoader(SST2SequenceSet(tr_raw, vocab), batch_size=64, shuffle=True, collate_fn=pad_collate)
    va_loader = DataLoader(SST2SequenceSet(va_raw, vocab), batch_size=128, shuffle=False, collate_fn=pad_collate)

    arch_configs = [
        ("Single LSTM (1L)", {"layers": 1, "bidir": False}),
        ("Stacked LSTM (2L)", {"layers": 2, "bidir": False}),
        ("Bi-LSTM (1L)", {"layers": 1, "bidir": True}),
    ]

    metrics: Dict[str, Dict[str, float]] = {}
    for label, kwargs in arch_configs:
        fix_seed(149)
        net = MaskedSentimentLSTM(len(vocab), **kwargs).to(dev)
        n_params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        t_start = time.time()
        val_accs: List[float] = []

        for _ in range(8):
            net.train()
            for xb, _, yb in tr_loader:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = loss_fn(net(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            hits, total = 0, 0
            with torch.no_grad():
                for xb, _, yb in va_loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    hits += (net(xb).argmax(1) == yb).sum().item()
                    total += len(yb)
            val_accs.append(hits / total)

        duration = time.time() - t_start
        best_acc = max(val_accs)
        metrics[label] = {"acc": best_acc, "params": float(n_params), "time": duration}
        print(f"[SST-2] {label:<18s} | Best Val Acc: {best_acc:.4f} | Params: {n_params:,} | Time: {duration:.2f}s")

    names = list(metrics.keys())
    accs_pct = [metrics[k]["acc"] * 100 for k in names]
    params_k = [metrics[k]["params"] / 1000.0 for k in names]
    times_s = [metrics[k]["time"] for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    bar_colors = ["#1d4ed8", "#7c3aed", "#0f766e"]

    b0 = axes[0].bar(names, accs_pct, color=bar_colors, width=0.55)
    axes[0].set_title("Best Validation Accuracy (%)", fontweight="bold")
    axes[0].set_ylim(55, 90)
    axes[0].grid(True, axis="y")
    for b in b0:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.2f}%", ha="center", fontsize=8.5, fontweight="bold")

    b1 = axes[1].bar(names, params_k, color=bar_colors, width=0.55)
    axes[1].set_title("Trainable Parameters (K)", fontweight="bold")
    axes[1].set_ylim(0, max(params_k) * 1.18)
    axes[1].grid(True, axis="y")
    for b in b1:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{b.get_height():.1f}K", ha="center", fontsize=8.5, fontweight="bold")

    b2 = axes[2].bar(names, times_s, color=bar_colors, width=0.55)
    axes[2].set_title("Training Duration (s)", fontweight="bold")
    axes[2].set_ylim(0, max(times_s) * 1.18)
    axes[2].grid(True, axis="y")
    for b in b2:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.2f}s", ha="center", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", rotation=12)

    fig.suptitle("SST-2 Masked LSTM Variants Comparison", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "sentiment_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    init_plot_theme()
    dev = torch.device("cpu")
    print(f"Execution Device: {dev}")
    mem_loader = run_memory_benchmark(dev)
    run_clipping_demo(mem_loader, dev)
    run_sst2_comparison(dev)


if __name__ == "__main__":
    mirror = LogMirror(OUTPUT_DIR / "output.txt")
    with contextlib.redirect_stdout(mirror):
        main()
    mirror.close()
