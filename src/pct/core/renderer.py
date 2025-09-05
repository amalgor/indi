import torch
import torch.nn as nn

class LinearRho(nn.Module):
    def __init__(self, k: int, d: int):
        super().__init__()
        self.lin = nn.Linear(k, d)

    def forward(self, z_seq: torch.Tensor) -> torch.Tensor:
        return self.lin(z_seq).tanh()

    __call__ = forward
