import torch
import torch.nn as nn

class MultiScaleComplexity(nn.Module):
    """
    Very simple proxy: normalized rolling variance across features per time-step.
    Returns A_seq in [0,1] roughly.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def proxy(self, y_seq: torch.Tensor) -> torch.Tensor:
        # y_seq: [B,T,m]
        var = y_seq.var(dim=-1, unbiased=False)  # [B,T]
        # normalize per-batch
        vmin = var.amin(dim=1, keepdim=True)     # [B,1]
        vmax = var.amax(dim=1, keepdim=True)     # [B,1]
        norm = (var - vmin) / (vmax - vmin + self.eps)
        return norm.unsqueeze(-1)                # [B,T,1]

    def estimate(self, A_seq: torch.Tensor) -> torch.Tensor:
        # identity for now (could learn calibration Pi)
        return A_seq
