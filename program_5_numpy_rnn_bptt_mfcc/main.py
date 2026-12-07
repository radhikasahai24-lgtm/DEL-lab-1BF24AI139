"""Program 5: Pure NumPy RNN with BPTT, Gradient Verification & Spoken Digit MFCC Classification."""

from __future__ import annotations

import contextlib
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fftpack import dct
from scipy.io import wavfile

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR.parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def setup_style() -> None:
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


class ScratchTanhRNN:
    """Vanilla many-to-one tanh RNN implemented purely with NumPy."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int) -> None:
        scale = 0.1
        self.W_xh = np.random.randn(in_dim, hid_dim) * scale
        self.W_hh = np.random.randn(hid_dim, hid_dim) * scale
        self.W_hy = np.random.randn(hid_dim, out_dim) * scale
        self.b_h = np.zeros(hid_dim)
        self.b_y = np.zeros(out_dim)

    def forward(self, seq_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        bsz, steps, _ = seq_batch.shape
        hid_dim = self.W_hh.shape[0]
        states = np.zeros((bsz, steps + 1, hid_dim))
        for t in range(steps):
            pre_act = seq_batch[:, t, :] @ self.W_xh + states[:, t, :] @ self.W_hh + self.b_h
            states[:, t + 1, :] = np.tanh(pre_act)
        logits = states[:, -1, :] @ self.W_hy + self.b_y
        return logits, states

    def backward_through_time(
        self, seq_batch: np.ndarray, targets: np.ndarray
    ) -> Tuple[float, Dict[str, np.ndarray], np.ndarray]:
        bsz, steps, _ = seq_batch.shape
        logits, states = self.forward(seq_batch)
        logits_stable = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(logits_stable)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        ce_loss = float(-np.mean(np.log(probs[np.arange(bsz), targets] + 1e-12)))

        d_logits = probs.copy()
        d_logits[np.arange(bsz), targets] -= 1.0
        d_logits /= bsz

        grads: Dict[str, np.ndarray] = {
            "W_hy": states[:, -1, :].T @ d_logits,
            "b_y": d_logits.sum(axis=0),
            "W_xh": np.zeros_like(self.W_xh),
            "W_hh": np.zeros_like(self.W_hh),
            "b_h": np.zeros_like(self.b_h),
        }
        d_h_next = d_logits @ self.W_hy.T

        for t in reversed(range(steps)):
            h_cur = states[:, t + 1, :]
            h_prev = states[:, t, :]
            d_pre = (1.0 - h_cur ** 2) * d_h_next
            grads["W_xh"] += seq_batch[:, t, :].T @ d_pre
            grads["W_hh"] += h_prev.T @ d_pre
            grads["b_h"] += d_pre.sum(axis=0)
            d_h_next = d_pre @ self.W_hh.T

        return ce_loss, grads, states


def verify_gradients() -> np.ndarray:
    probe_rnn = ScratchTanhRNN(in_dim=4, hid_dim=6, out_dim=3)
    x_test = np.random.randn(5, 6, 4)
    y_test = np.array([0, 1, 2, 1, 0])
    _, exact_grads, hidden_trace = probe_rnn.backward_through_time(x_test, y_test)

    delta = 1e-5
    print("[Numerical Gradient Verification]")
    for p_name in ["W_xh", "W_hh", "W_hy", "b_h", "b_y"]:
        tensor = getattr(probe_rnn, p_name)
        fd_grad = np.zeros_like(tensor)
        it = np.nditer(tensor, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            saved = tensor[idx]
            tensor[idx] = saved + delta
            l_plus, _, _ = probe_rnn.backward_through_time(x_test, y_test)
            tensor[idx] = saved - delta
            l_minus, _, _ = probe_rnn.backward_through_time(x_test, y_test)
            tensor[idx] = saved
            fd_grad[idx] = (l_plus - l_minus) / (2.0 * delta)
            it.iternext()
        rel_err = np.linalg.norm(fd_grad - exact_grads[p_name]) / (
            np.linalg.norm(fd_grad) + np.linalg.norm(exact_grads[p_name]) + 1e-12
        )
        print(f"  {p_name:<5s} relative error: {rel_err:.2e}")
    return hidden_trace


def compute_mfcc(waveform: np.ndarray, sample_rate: int = 8000, n_ceps: int = 13, target_frames: int = 20) -> np.ndarray:
    sig = waveform.astype(np.float32)
    if sig.ndim > 1:
        sig = sig[:, 0]
    sig = sig / (np.max(np.abs(sig)) + 1e-8)
    emphasized = np.append(sig[0], sig[1:] - 0.97 * sig[:-1])

    win_len = int(0.025 * sample_rate)
    hop_len = int(0.010 * sample_rate)
    n_len = len(emphasized)
    n_frames = max(1, int(np.ceil((n_len - win_len) / hop_len)) + 1)
    pad_total = (n_frames - 1) * hop_len + win_len
    padded = np.append(emphasized, np.zeros(max(0, pad_total - n_len), dtype=np.float32))

    grid = np.tile(np.arange(win_len), (n_frames, 1)) + np.tile(
        np.arange(0, n_frames * hop_len, hop_len), (win_len, 1)
    ).T
    frames = padded[grid] * np.hamming(win_len)

    n_fft = 512
    power_spec = (1.0 / n_fft) * (np.abs(np.fft.rfft(frames, n_fft)) ** 2)

    n_filters = 26
    mel_low = 0.0
    mel_high = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mel_grid = np.linspace(mel_low, mel_high, n_filters + 2)
    hz_grid = 700.0 * (10.0 ** (mel_grid / 2595.0) - 1.0)
    bin_idx = np.floor((n_fft + 1) * hz_grid / sample_rate).astype(int)

    filterbank = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        left, center, right = bin_idx[m - 1], bin_idx[m], bin_idx[m + 1]
        for k in range(left, center):
            filterbank[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, right):
            filterbank[m - 1, k] = (right - k) / max(1, right - center)

    energies = np.dot(power_spec, filterbank.T)
    energies = np.where(energies == 0, np.finfo(float).eps, energies)
    mfcc = dct(np.log(energies), type=2, axis=1, norm="ortho")[:, :n_ceps]

    if len(mfcc) >= target_frames:
        picks = np.linspace(0, len(mfcc) - 1, target_frames).astype(int)
        mfcc = mfcc[picks]
    else:
        mfcc = np.vstack([mfcc, np.zeros((target_frames - len(mfcc), n_ceps))])
    return mfcc


def main() -> None:
    setup_style()
    np.random.seed(149)

    hidden_trace = verify_gradients()

    fig, (ax_hm, ax_norm) = plt.subplots(1, 2, figsize=(10.8, 4.0), gridspec_kw={"width_ratios": [2.2, 1.0]})
    im = ax_hm.imshow(hidden_trace[0, 1:, :].T, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax_hm, label="tanh(h_t)")
    ax_hm.set_title("Hidden-State Trajectory Across Steps", fontweight="bold")
    ax_hm.set_xlabel("Time Step")
    ax_hm.set_ylabel("Hidden Neuron")

    l2_norms = np.linalg.norm(hidden_trace[0, 1:, :], axis=1)
    ax_norm.plot(np.arange(1, len(l2_norms) + 1), l2_norms, marker="o", color="#0f766e", linewidth=2.0)
    ax_norm.set_title("Hidden State L2 Norm", fontweight="bold")
    ax_norm.set_xlabel("Time Step")
    ax_norm.set_ylabel("||h_t||_2")
    ax_norm.grid(True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "hidden_state_evolution.png", dpi=160)
    plt.close(fig)

    fsdd_root = CACHE_DIR / "fsdd"
    wav_folder = fsdd_root / "free-spoken-digit-dataset-master" / "recordings"
    if not wav_folder.exists():
        fsdd_root.mkdir(parents=True, exist_ok=True)
        archive = fsdd_root / "fsdd.zip"
        src_url = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
        print(f"\nDownloading FSDD dataset from {src_url} ...")
        urllib.request.urlretrieve(src_url, archive)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(fsdd_root)

    wav_paths = sorted(wav_folder.glob("*.wav"))[:1000]
    feats, digits = [], []
    for wp in wav_paths:
        digit = int(wp.name.split("_")[0])
        sr, audio = wavfile.read(wp)
        feats.append(compute_mfcc(audio, sample_rate=sr, n_ceps=13, target_frames=20))
        digits.append(digit)

    x_all = np.asarray(feats, dtype=np.float32)
    y_all = np.asarray(digits, dtype=np.int64)
    order = np.random.permutation(len(x_all))
    n_split = int(0.8 * len(x_all))
    x_tr, y_tr = x_all[order[:n_split]], y_all[order[:n_split]]
    x_te, y_te = x_all[order[n_split:]], y_all[order[n_split:]]

    mu = x_tr.mean(axis=(0, 1), keepdims=True)
    sigma = x_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    x_tr = (x_tr - mu) / sigma
    x_te = (x_te - mu) / sigma
    print(f"FSDD MFCC Dataset -> Train: {x_tr.shape}, Test: {x_te.shape}")

    model = ScratchTanhRNN(in_dim=13, hid_dim=64, out_dim=10)
    param_names = ["W_xh", "W_hh", "W_hy", "b_h", "b_y"]
    rms_sq = {k: np.zeros_like(getattr(model, k)) for k in param_names}

    lr, rho, eps_rms = 3e-3, 0.9, 1e-8
    batch_sz, num_epochs = 64, 45
    loss_hist, acc_hist = [], []
    final_preds = np.zeros_like(y_te)

    for ep in range(num_epochs):
        perm = np.random.permutation(len(x_tr))
        ep_loss, n_batches = 0.0, 0
        for s in range(0, len(x_tr), batch_sz):
            xb = x_tr[perm[s : s + batch_sz]]
            yb = y_tr[perm[s : s + batch_sz]]
            loss_val, grads, _ = model.backward_through_time(xb, yb)
            ep_loss += loss_val
            n_batches += 1
            for pname in param_names:
                g = np.clip(grads[pname], -5.0, 5.0)
                rms_sq[pname] = rho * rms_sq[pname] + (1.0 - rho) * (g ** 2)
                updated = getattr(model, pname) - lr * g / (np.sqrt(rms_sq[pname]) + eps_rms)
                setattr(model, pname, updated)

        loss_hist.append(ep_loss / n_batches)
        te_logits, _ = model.forward(x_te)
        final_preds = te_logits.argmax(axis=1)
        te_acc = float(np.mean(final_preds == y_te))
        acc_hist.append(te_acc)
        if (ep + 1) % 5 == 0 or ep == num_epochs - 1:
            print(f"Epoch {ep+1:02d} | Train Loss: {loss_hist[-1]:.4f} | Test Acc: {te_acc:.4f}")

    print(f"Peak Test Accuracy: {max(acc_hist):.4f}")

    conf = np.zeros((10, 10), dtype=int)
    for yt, yp in zip(y_te, final_preds):
        conf[yt, yp] += 1

    ep_axis = np.arange(1, num_epochs + 1)
    fig, (ax_l, ax_a, ax_c) = plt.subplots(1, 3, figsize=(14.5, 4.3))
    ax_l.plot(ep_axis, loss_hist, color="#be123c", linewidth=2.0)
    ax_l.set_title("NumPy RNN Training Loss (FSDD)", fontweight="bold")
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Cross-Entropy Loss")
    ax_l.grid(True)

    ax_a.plot(ep_axis, [a * 100 for a in acc_hist], color="#0f766e", linewidth=2.0)
    ax_a.set_title("Spoken Digit Test Accuracy (%)", fontweight="bold")
    ax_a.set_xlabel("Epoch")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.grid(True)

    hm = ax_c.imshow(conf, cmap="YlGnBu")
    for r in range(10):
        for c in range(10):
            if conf[r, c] > 0:
                ax_c.text(
                    c, r, str(conf[r, c]),
                    ha="center", va="center",
                    fontsize=7.5,
                    color="white" if conf[r, c] > conf.max() * 0.55 else "#0f172a",
                )
    ax_c.set_title("Test Confusion Matrix (0-9)", fontweight="bold")
    ax_c.set_xlabel("Predicted Digit")
    ax_c.set_ylabel("True Digit")
    ax_c.set_xticks(range(10))
    ax_c.set_yticks(range(10))
    fig.colorbar(hm, ax=ax_c)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mfcc_digit_classification.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    mirror = LogMirror(OUTPUT_DIR / "output.txt")
    with contextlib.redirect_stdout(mirror):
        main()
    mirror.close()
