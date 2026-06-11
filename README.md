# Cat vs Dog Classifier — Entropy & Cross-Entropy

Binary image classifier (cat / dog) built to study **entropy** and **cross-entropy** in machine learning. Uses CIFAR-10 filtered to two classes, trained with a manually implemented cross-entropy loss, and analysed with manually implemented entropy and CE metrics.

---

## Project structure

```
ml-classes/
├── entropy.py      # Entry point — run this
├── config.py       # Hyper-parameters and constants
├── dataset.py      # CIFAR-10 data loading (cat + dog only)
├── model.py        # SimpleCNN architecture
├── loss.py         # CustomCrossEntropyLoss (no torch built-ins)
├── train.py        # Training loop
├── metrics.py      # compute_entropy(), compute_cross_entropy()
├── visualize.py    # 5 diagnostic plots
├── report.tex      # LaTeX report (mathematical analysis)
└── plots/          # Generated plots (created on first run)
    ├── 01_training_curves.png
    ├── 02_entropy_histogram.png
    ├── 03_boxplots.png
    ├── 04_confidence_vs_loss.png
    └── 05_example_images.png
```

---

## Requirements

Python 3.10+ with the following packages:

```
torch>=2.0
torchvision
datasets          # HuggingFace — used to download CIFAR-10
matplotlib
numpy
```

Install with:

```bash
pip install torch torchvision datasets matplotlib numpy
```

---

## Running the pipeline

```bash
python entropy.py
```

This runs the full pipeline in order:

1. Downloads CIFAR-10 from HuggingFace Hub (cached after first run, ~150 MB)
2. Filters to cat (class 3) and dog (class 5) → 10 000 train / 2 000 test samples
3. Trains SimpleCNN for 15 epochs using the custom cross-entropy loss
4. Collects softmax probabilities on the test set
5. Computes per-sample entropy and cross-entropy
6. Saves 5 plots to `plots/`
7. Prints a summary with statistics and key insights

Expected runtime: **~10 min on CPU**, ~1 min with CUDA.

---

## Configuration

All hyper-parameters are in `config.py`:

| Variable | Default | Description |
|---|---|---|
| `EPOCHS` | `15` | Number of training epochs |
| `BATCH_SIZE` | `64` | Mini-batch size |
| `LR` | `1e-3` | Initial Adam learning rate |
| `CIFAR_CAT` | `3` | CIFAR-10 class index for cat |
| `CIFAR_DOG` | `5` | CIFAR-10 class index for dog |

The LR scheduler (`ReduceLROnPlateau`) halves the learning rate after 2 epochs of no improvement on validation loss.

---

## Model architecture — `SimpleCNN`

```
Input: (B, 3, 32, 32)

Feature extractor (3 conv blocks):
  Conv2d(3→32, k=3, p=1) → BN → ReLU → MaxPool2d(2)   # 32×32 → 16×16
  Conv2d(32→64, k=3, p=1) → BN → ReLU → MaxPool2d(2)  # 16×16 →  8×8
  Conv2d(64→128, k=3, p=1) → BN → ReLU → MaxPool2d(2) #  8×8  →  4×4

Classifier head:
  Flatten → Dropout(0.5) → Linear(2048, 256) → ReLU → Dropout(0.3) → Linear(256, 2)

Output: 2 raw logits (cat, dog)
```

Total trainable parameters: **618 754**

Softmax is applied *outside* the model — inside `CustomCrossEntropyLoss` during training, and via `softmax_numpy()` at evaluation time.

---

## Custom loss — `CustomCrossEntropyLoss`

Implemented in `loss.py` without using `torch.nn.CrossEntropyLoss`.

**Formula:** `H(p, q) = -log q(y)` where `y` is the true class index.

**Implementation steps:**
1. Numerically stable softmax: subtract row-max before `exp()` to prevent overflow
2. Index into the softmax output at the true class position
3. Compute `-log(q(y) + eps)` to guard against `log(0)`
4. Average over the batch → scalar loss

---

## Entropy — `compute_entropy`

Implemented in `metrics.py`.

**Formula:** `H(p) = -∑ p(x) log₂ p(x)` — result in bits.

**Edge case:** `0 * log(0)` is set to 0 using `np.where(probs > 0, ...)`.

---

## Cross-entropy — `compute_cross_entropy`

Implemented in `metrics.py`.

**Formula:** `H(p, q) = -log₂ q(y)` — result in bits per sample.

Gathers the predicted probability at the true class index, then returns its negative log₂.

---

## Output plots

| Plot | What it shows |
|---|---|
| `01_training_curves.png` | Loss and accuracy vs epoch for train/val |
| `02_entropy_histogram.png` | Distribution of H(p) split by correct/incorrect |
| `03_boxplots.png` | Box plots of entropy and CE loss by correctness |
| `04_confidence_vs_loss.png` | Scatter of confidence vs CE loss |
| `05_example_images.png` | Example images across 3 entropy categories |

---

## Compiling the report

The full mathematical analysis is in `report.tex`. Compile with:

```bash
pdflatex report.tex
pdflatex report.tex   # second pass for table of contents
```

Requires a standard LaTeX distribution (TeX Live or MiKTeX) with `amsmath`, `graphicx`, `booktabs`, `enumitem`, `mathtools`, and `float`.

