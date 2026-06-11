import torch
import torch.nn as nn


class CustomCrossEntropyLoss(nn.Module):
    """H(p, q) = -log q(y) averaged over a batch."""

    def __init__(self, eps: float = 1e-9):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Numerically stable softmax: subtract row-max before exp()
        shifted = logits - logits.max(dim=1, keepdim=True).values
        exp_z   = torch.exp(shifted)
        probs   = exp_z / exp_z.sum(dim=1, keepdim=True)   # (N, C)

        # Gather q(y) — probability assigned to the true class
        N          = logits.size(0)
        true_probs = probs[torch.arange(N), targets]        # (N,)

        # -log q(y) averaged over the batch
        return -torch.log(true_probs + self.eps).mean()
