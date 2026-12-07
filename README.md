# Deep Learning Lab (`24AM5PCDEL`) — `1BF24AI149`

Practical implementations, console logs, and generated visualizations for the six **Deep Learning (`24AM5PCDEL`)** lab modules. Each module is organized into an independent directory containing a modular `main.py` script and an `outputs/` subdirectory storing all saved figures and captured logs.

---

## Directory Layout

```text
1BF24AI149/
├── .gitignore
├── README.md
├── program_1_optimization_regularization/
│   ├── main.py
│   └── outputs/
├── program_2_hf_and_cnn_basics/
│   ├── main.py
│   └── outputs/
├── program_3_residual_cnn_transfer_gradcam/
│   ├── main.py
│   └── outputs/
├── program_4_text_cnn_agnews/
│   ├── main.py
│   └── outputs/
├── program_5_numpy_rnn_bptt_mfcc/
│   ├── main.py
│   └── outputs/
└── program_6_rnn_lstm_gru_sentiment/
    ├── main.py
    └── outputs/
```

Cached datasets (`FashionMNIST`, `uoft-cs/cifar10`, `AG News`, `SST-2`, and `FSDD`) reside under a shared `data/` directory and are ignored by Git via `.gitignore` alongside `.venv/` and `__pycache__/`.

---

## Environment & Execution

Set up a virtual environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision numpy matplotlib scipy scikit-learn datasets huggingface_hub pillow
```

Execute any module directly from inside `1BF24AI149/`:

```powershell
python .\program_1_optimization_regularization\main.py
```

---

## Lab Modules & Verified Results

### Module 1 — Optimization, Regularization & Residual MLPs
**Script:** [`program_1_optimization_regularization/main.py`](./program_1_optimization_regularization/main.py)

- Built Full-Batch, Stochastic, and Mini-Batch Gradient Descent in NumPy on a synthetic linear regression task over 45 epochs (`Final MSE -> Full-Batch: 0.03408, Stochastic: 0.03448, Mini-Batch: 0.03360`).
- Evaluated `SGD + Nesterov`, `RMSprop`, and `Adam` with constant vs. `StepLR` learning-rate decay on a Fashion-MNIST subset (6,000 train / 2,000 validation), where `RMSprop (StepLR)` achieved `85.50%` validation accuracy (`0.4380` loss).
- Analyzed overfitting on a constrained 1,200-sample split (`96.50%` train vs. `79.60%` validation accuracy) and benchmarked Dropout (`p=0.4`, `79.70%`), L2 weight decay (`5e-3`, `80.00%`), geometric augmentation (`77.95%`), and combined regularization with early stopping (halted at epoch 14).
- Contrasted a 7-hidden-layer Plain MLP (`82.55%` val accuracy) against a 3-skip-block Residual MLP (`84.65%` val accuracy) under matching optimization settings.

**Artifacts:** [`gd_variants.png`](./program_1_optimization_regularization/outputs/gd_variants.png) · [`optimizers_lr.png`](./program_1_optimization_regularization/outputs/optimizers_lr.png) · [`regularization_early_stopping.png`](./program_1_optimization_regularization/outputs/regularization_early_stopping.png) · [`plain_vs_residual_mlp.png`](./program_1_optimization_regularization/outputs/plain_vs_residual_mlp.png) · [`output.txt`](./program_1_optimization_regularization/outputs/output.txt)

---

### Module 2 — Hugging Face Hub, Scratch NumPy Conv/Pool & Basic CNN
**Script:** [`program_2_hf_and_cnn_basics/main.py`](./program_2_hf_and_cnn_basics/main.py)

- Streamed `uoft-cs/cifar10` splits via `datasets.load_dataset` and queried the `microsoft/resnet-18` model card metadata through `huggingface_hub.ModelCard`.
- Implemented `numpy_conv2d` and `numpy_maxpool2d` from scratch and verified output shapes on CIFAR-10 sample `#7` (`32x32`) using `3x3` and `5x5` horizontal Sobel filters across strides `1, 2` and paddings `0, 1, 2`.
- Trained a 3-layer PyTorch CNN (`SimpleCifarCNN`) for 15 epochs on 10,000 training / 2,000 test CIFAR-10 images, reaching a peak test accuracy of `66.35%` at epoch 11 (`65.90%` at epoch 15).

**Artifacts:** [`numpy_conv_pool.png`](./program_2_hf_and_cnn_basics/outputs/numpy_conv_pool.png) · [`cifar10_basic_cnn.png`](./program_2_hf_and_cnn_basics/outputs/cifar10_basic_cnn.png) · [`output.txt`](./program_2_hf_and_cnn_basics/outputs/output.txt)

---

### Module 3 — Residual CNNs, ResNet-18 Transfer Learning & Grad-CAM
**Script:** [`program_3_residual_cnn_transfer_gradcam/main.py`](./program_3_residual_cnn_transfer_gradcam/main.py)

- Benchmarked compact convolutional networks on CIFAR-10 (8,000 train / 2,000 test): Plain CNN without BatchNorm/Augmentation (`44.50%`), Plain CNN with BatchNorm + Augmentation (`61.00%`), and Residual CNN with BatchNorm + Augmentation (`62.80%`).
- Compared `ResNet-18` transfer learning strategies at `96x96` resolution: frozen backbone (`70.00%` test accuracy) vs. partial fine-tuning of `layer4` and `fc` (`82.90%` test accuracy).
- Extracted intermediate `layer4` filter activation maps and generated Grad-CAM attribution overlays for CIFAR-10 test samples `#1, #5, #9, #14`.

**Artifacts:** [`plain_vs_residual_cnn.png`](./program_3_residual_cnn_transfer_gradcam/outputs/plain_vs_residual_cnn.png) · [`transfer_learning.png`](./program_3_residual_cnn_transfer_gradcam/outputs/transfer_learning.png) · [`feature_maps.png`](./program_3_residual_cnn_transfer_gradcam/outputs/feature_maps.png) · [`gradcam.png`](./program_3_residual_cnn_transfer_gradcam/outputs/gradcam.png) · [`output.txt`](./program_3_residual_cnn_transfer_gradcam/outputs/output.txt)

---

### Module 4 — Multi-Kernel 1D CNN & Typo Robustness on AG News
**Script:** [`program_4_text_cnn_agnews/main.py`](./program_4_text_cnn_agnews/main.py)

- Built a Mean-Pool embedding classifier and a Multi-Kernel 1D CNN (`kernels = 3, 4, 5`) over 12,000 AG News training articles and 2,000 test articles (vocabulary size `12,002`).
- Evaluated an input-dropout noise-augmentation strategy (`token_drop_prob=0.15`) against character-swap spelling corruptions (`inject_typos`):

| Architecture | Parameters | Clean Test Acc | Spelling-Error Test Acc |
| --- | ---: | ---: | ---: |
| Mean-Pool Baseline | 772,548 | 85.00% | 83.75% |
| Multi-Kernel 1D CNN | 818,244 | 83.80% | 83.30% |
| Multi-Kernel CNN + Noise Aug | 818,244 | **85.60%** | **84.65%** (+1.35%) |

**Artifacts:** [`agnews_comparison.png`](./program_4_text_cnn_agnews/outputs/agnews_comparison.png) · [`ablation_bar.png`](./program_4_text_cnn_agnews/outputs/ablation_bar.png) · [`output.txt`](./program_4_text_cnn_agnews/outputs/output.txt)

---

### Module 5 — NumPy RNN, BPTT Verification & FSDD MFCC Classification
**Script:** [`program_5_numpy_rnn_bptt_mfcc/main.py`](./program_5_numpy_rnn_bptt_mfcc/main.py)

- Implemented a pure NumPy many-to-one `tanh` RNN (`ScratchTanhRNN`) with explicit Backpropagation Through Time (BPTT).
- Validated analytical gradients against central finite differences across all five parameter tensors (`W_xh`, `W_hh`, `W_hy`, `b_h`, `b_y`), keeping all relative errors `<= 6.15e-10`.
- Visualized hidden-state trajectories alongside per-step L2 norms.
- Extracted 13-coefficient MFCC sequences (20 frames) from 1,000 FSDD audio clips using `scipy` and trained the NumPy RNN with RMSprop for 45 epochs, reaching `100.00%` test accuracy (`1.0000` peak and final accuracy).

**Artifacts:** [`hidden_state_evolution.png`](./program_5_numpy_rnn_bptt_mfcc/outputs/hidden_state_evolution.png) · [`mfcc_digit_classification.png`](./program_5_numpy_rnn_bptt_mfcc/outputs/mfcc_digit_classification.png) · [`output.txt`](./program_5_numpy_rnn_bptt_mfcc/outputs/output.txt)

---

### Module 6 — Recurrent Cell Comparison, Gradient Clipping & SST-2 Sentiment
**Script:** [`program_6_rnn_lstm_gru_sentiment/main.py`](./program_6_rnn_lstm_gru_sentiment/main.py)

- Evaluated `SimpleRNN`, `LSTM`, and `GRU` on a `T=30` synthetic sequence-memory benchmark, with all three architectures converging to `100.00%` test accuracy within 30 epochs.
- Reproduced exploding gradients in an amplified ReLU RNN (`max unclipped L2 norm = 17,854,062,655.604` before NaN divergence) and demonstrated bounded updates via `clip_grad_norm_(..., max_norm=1.0)` (`max post-clip norm = 1.349`).
- Trained masked LSTM sentiment classifiers on SST-2 (`8,000` training samples, `872` validation samples):

| Variant | Best Val Acc | Parameters | CPU Time |
| --- | ---: | ---: | ---: |
| Single LSTM (1L) | 75.92% | 394,114 | 21.95s |
| Stacked LSTM (2L) | 75.57% | 427,394 | 43.99s |
| Bi-LSTM (1L) | **76.38%** | 427,522 | 35.78s |

**Artifacts:** [`synthetic_memory.png`](./program_6_rnn_lstm_gru_sentiment/outputs/synthetic_memory.png) · [`gradient_norms_clipping.png`](./program_6_rnn_lstm_gru_sentiment/outputs/gradient_norms_clipping.png) · [`sentiment_comparison.png`](./program_6_rnn_lstm_gru_sentiment/outputs/sentiment_comparison.png) · [`output.txt`](./program_6_rnn_lstm_gru_sentiment/outputs/output.txt)
