import torch
import torch.nn as nn

class SelfGate(nn.Module):
    """
    Gating content by identification intensity I in [0,1].
    C_tilde = C * (1 - alpha * I)
    precision g(I) = exp(alpha * I)
    """
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def gate(self, C_seq: torch.Tensor, I_seq: torch.Tensor) -> torch.Tensor:
        # broadcast I_seq [B,T,1] to C_seq [B,T,D]
        return C_seq * (1.0 - torch.clamp(self.alpha, min=0.0) * I_seq)

    def precision(self, I_seq: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.clamp(self.alpha, min=0.0) * I_seq)
