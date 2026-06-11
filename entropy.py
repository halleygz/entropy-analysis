import torch
import numpy as np

import config
from dataset   import get_loaders
from model     import build_model
from train     import run_training
from metrics   import (collect_predictions, compute_entropy,
                       compute_cross_entropy, print_summary)
from visualize import (plot_training_curves, plot_entropy_histogram,
                       plot_boxplots, plot_confidence_vs_loss,
                       plot_example_images)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"Using device: {config.DEVICE}")

    # 1. Data
    train_loader, test_loader = get_loaders()

    # 2. Model
    model = build_model()

    # 3-4. Train
    train_losses, val_losses, train_accs, val_accs = run_training(
        model, train_loader, test_loader
    )

    # 5. Collect predictions
    all_probs, all_labels, all_images, all_preds, correct_mask = collect_predictions(
        model, test_loader
    )
    confidence = all_probs.max(axis=1)

    # 6. Entropy
    entropies = compute_entropy(all_probs)

    # 7. Cross-entropy loss
    ce_losses = compute_cross_entropy(all_probs, all_labels)

    # 8. Plots
    plot_training_curves(train_losses, val_losses, train_accs, val_accs)
    plot_entropy_histogram(entropies, correct_mask)
    plot_boxplots(entropies, ce_losses, correct_mask)
    plot_confidence_vs_loss(confidence, ce_losses, correct_mask)
    plot_example_images(
        all_images, all_labels, all_preds,
        entropies, ce_losses, correct_mask, confidence,
    )

    # 9. Summary
    print_summary(entropies, ce_losses, correct_mask, confidence)


if __name__ == "__main__":
    main()
