import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import CLASS_NAMES, CIFAR_MEAN, CIFAR_STD

os.makedirs("plots", exist_ok=True)

_MEAN = np.array(CIFAR_MEAN)
_STD  = np.array(CIFAR_STD)


def denorm(img_chw: np.ndarray) -> np.ndarray:
    """Un-normalise a (C, H, W) tensor back to a displayable (H, W, 3) array."""
    img = img_chw.transpose(1, 2, 0) * _STD + _MEAN
    return np.clip(img, 0, 1)


def plot_training_curves(train_losses, val_losses, train_accs, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(train_losses, label="Train", color="steelblue")
    axes[0].plot(val_losses,   label="Val",   color="tomato")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss (bits)")
    axes[0].set_title("Loss Curves — custom cross-entropy loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot([a * 100 for a in train_accs], label="Train", color="steelblue")
    axes[1].plot([a * 100 for a in val_accs],   label="Val",   color="tomato")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy Curves")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/01_training_curves.png", dpi=150)
    plt.show()
    print("Saved plots/01_training_curves.png")


def plot_entropy_histogram(entropies: np.ndarray, correct_mask: np.ndarray):
    fig, ax = plt.subplots(figsize=(9, 4))

    ax.hist(entropies[correct_mask],  bins=50, alpha=0.6,
            label="Correct",   color="steelblue", edgecolor="white")
    ax.hist(entropies[~correct_mask], bins=50, alpha=0.6,
            label="Incorrect", color="tomato",    edgecolor="white")
    ax.axvline(entropies[correct_mask].mean(), color="steelblue",
               linestyle="--", linewidth=1.5,
               label=f"Mean correct  {entropies[correct_mask].mean():.3f} bits")
    ax.axvline(entropies[~correct_mask].mean(), color="tomato",
               linestyle="--", linewidth=1.5,
               label=f"Mean incorrect {entropies[~correct_mask].mean():.3f} bits")

    ax.set_xlabel("Entropy H(p)  [bits]")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Prediction Entropy\nH(p) = -∑ p(x) log₂ p(x)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/02_entropy_histogram.png", dpi=150)
    plt.show()
    print("Saved plots/02_entropy_histogram.png")


def plot_boxplots(entropies: np.ndarray, ce_losses: np.ndarray,
                  correct_mask: np.ndarray):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].boxplot(
        [entropies[correct_mask], entropies[~correct_mask]],
        tick_labels=["Correct", "Incorrect"],
        patch_artist=True,
        boxprops=dict(facecolor="steelblue", alpha=0.6),
        medianprops=dict(color="black", linewidth=2),
        notch=True,
    )
    axes[0].set_ylabel("Entropy H(p)  [bits]")
    axes[0].set_title("Entropy: Correct vs Incorrect")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(
        [ce_losses[correct_mask], ce_losses[~correct_mask]],
        tick_labels=["Correct", "Incorrect"],
        patch_artist=True,
        boxprops=dict(facecolor="tomato", alpha=0.6),
        medianprops=dict(color="black", linewidth=2),
        notch=True,
    )
    axes[1].set_ylabel("Cross-Entropy Loss H(p,q)  [bits]")
    axes[1].set_title("Cross-Entropy Loss: Correct vs Incorrect")
    axes[1].grid(axis="y", alpha=0.3)

    plt.suptitle(
        "Box Plots — Entropy & Cross-Entropy Loss by Prediction Correctness",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("plots/03_boxplots.png", dpi=150)
    plt.show()
    print("Saved plots/03_boxplots.png")


def plot_confidence_vs_loss(confidence: np.ndarray, ce_losses: np.ndarray,
                             correct_mask: np.ndarray):
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(confidence[correct_mask],  ce_losses[correct_mask],
               s=5, alpha=0.4, color="steelblue", label="Correct")
    ax.scatter(confidence[~correct_mask], ce_losses[~correct_mask],
               s=5, alpha=0.4, color="tomato",    label="Incorrect")

    ax.set_xlabel("Model Confidence  max(softmax)  [0.5 → 1.0]")
    ax.set_ylabel("Cross-Entropy Loss H(p,q)  [bits]")
    ax.set_title("Confidence vs Cross-Entropy Loss\n"
                 "Top-right cluster = confident but WRONG (dangerous!)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/04_confidence_vs_loss.png", dpi=150)
    plt.show()
    print("Saved plots/04_confidence_vs_loss.png")


def plot_example_images(all_images, all_labels, all_preds,
                         entropies, ce_losses, correct_mask, confidence):
    sorted_by_ent   = np.argsort(entropies)
    low_ent_correct = [i for i in sorted_by_ent if  correct_mask[i]][:4]
    high_ent        = list(sorted_by_ent[-4:][::-1])
    low_ent_wrong   = [i for i in sorted_by_ent if not correct_mask[i]][:4]

    def _draw_row(ax_row, indices, border_color):
        for ax, idx in zip(ax_row, indices):
            ax.imshow(denorm(all_images[idx]))
            ax.axis("off")
            ok = bool(correct_mask[idx])
            ax.set_title(
                f"{'✓' if ok else '✗'} True:{CLASS_NAMES[all_labels[idx]]}\n"
                f"Pred:{CLASS_NAMES[all_preds[idx]]} ({confidence[idx]*100:.0f}%)\n"
                f"H={entropies[idx]:.3f}b  CE={ce_losses[idx]:.3f}b",
                fontsize=7.5, color="green" if ok else "red",
            )
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(border_color)
                spine.set_linewidth(3)

    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(3, 4, hspace=0.7, wspace=0.3)

    rows = [
        (low_ent_correct, "Low Entropy — Correct",                         "steelblue"),
        (high_ent,        "High Entropy — Uncertain",                       "orange"),
        (low_ent_wrong,   "Low Entropy — WRONG (confident but incorrect!)", "crimson"),
    ]

    for row_idx, (indices, label, color) in enumerate(rows):
        _draw_row([fig.add_subplot(gs[row_idx, col]) for col in range(4)],
                  indices, color)
        fig.text(0.01, 1 - (row_idx + 0.5) / 3,
                 label, va="center", ha="left",
                 fontsize=9, fontweight="bold", color=color, rotation=90)

    fig.suptitle(
        "Example Predictions\n"
        "b = bits  |  H = entropy  |  CE = cross-entropy loss",
        fontsize=11, fontweight="bold",
    )
    plt.savefig("plots/05_example_images.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved plots/05_example_images.png")
