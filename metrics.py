import numpy as np
import torch

from config import DEVICE


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax: softmax(z) = softmax(z - max(z))."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_z   = np.exp(shifted)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def compute_entropy(probs: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """H(p) = -∑ p(x) log₂ p(x) per sample. Returns (N,) array in bits."""
    safe_log = np.where(probs > 0, np.log2(probs + eps), 0.0)
    return -np.sum(probs * safe_log, axis=1)


def compute_cross_entropy(probs: np.ndarray,
                           labels: np.ndarray,
                           eps: float = 1e-9) -> np.ndarray:
    """H(p, q) = -log₂ q(y) per sample.  Returns (N,) array in bits."""
    true_class_probs = probs[np.arange(probs.shape[0]), labels]
    return -np.log2(true_class_probs + eps)


def collect_predictions(model, test_loader):
    model.eval()
    logits_list, labels_list, images_list = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            logits_list.append(model(images.to(DEVICE)).cpu().numpy())
            labels_list.append(labels.numpy())
            images_list.append(images.numpy())

    all_logits = np.concatenate(logits_list, axis=0)
    all_labels = np.concatenate(labels_list, axis=0)
    all_images = np.concatenate(images_list, axis=0)

    all_probs    = softmax_numpy(all_logits)
    all_preds    = all_probs.argmax(axis=1)
    correct_mask = (all_preds == all_labels)

    print(f"\nTest-set accuracy: {correct_mask.mean()*100:.2f}%")
    print(f"Correct predictions : {correct_mask.sum()}")
    print(f"Wrong predictions   : {(~correct_mask).sum()}")
    return all_probs, all_labels, all_images, all_preds, correct_mask


def print_summary(entropies, ce_losses, correct_mask, confidence, threshold: float = 0.8):
    n_total     = len(correct_mask)
    n_correct   = correct_mask.sum()
    n_incorrect = (~correct_mask).sum()

    high_conf_mask  = confidence >= threshold
    hc_acc          = correct_mask[high_conf_mask].mean()
    lc_acc          = correct_mask[~high_conf_mask].mean()
    confident_wrong = (high_conf_mask & ~correct_mask).sum()

    print("\n" + "=" * 60)
    print("  FINAL ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\nTotal test samples   : {n_total}")
    print(f"Correct              : {n_correct}  ({n_correct/n_total*100:.1f}%)")
    print(f"Incorrect            : {n_incorrect}  ({n_incorrect/n_total*100:.1f}%)")

    pct = threshold * 100
    print(f"\nConfidence ≥ {pct:.0f}% ({high_conf_mask.sum()} samples): "
          f"accuracy = {hc_acc*100:.1f}%")
    print(f"Confidence < {pct:.0f}% ({(~high_conf_mask).sum()} samples): "
          f"accuracy = {lc_acc*100:.1f}%")

    ratio = entropies[~correct_mask].mean() / entropies[correct_mask].mean()
    print(f"\nEntropy statistics (bits):")
    print(f"  Mean (all)       : {entropies.mean():.4f}")
    print(f"  Mean (correct)   : {entropies[correct_mask].mean():.4f}")
    print(f"  Mean (incorrect) : {entropies[~correct_mask].mean():.4f}")
    print(f"  → Incorrect predictions are ~{ratio:.1f}x more uncertain on average")

    print(f"\nCross-Entropy Loss statistics (bits):")
    print(f"  Mean (all)       : {ce_losses.mean():.4f}")
    print(f"  Mean (correct)   : {ce_losses[correct_mask].mean():.4f}")
    print(f"  Mean (incorrect) : {ce_losses[~correct_mask].mean():.4f}")

    print(f"\nConfident (≥{pct:.0f}%) but WRONG: {confident_wrong}  "
          f"({confident_wrong/high_conf_mask.sum()*100:.1f}% of confident predictions)")
