import torch
import torch.nn as nn
from .types import Generative

class StateSpaceModel(nn.Module):
    """
    Minimal amortized inference over sequences using a GRU encoder.
    """
    def __init__(self, m: int, k: int):
        super().__init__()
        self.gru = nn.GRU(input_size=m, hidden_size=k, num_layers=1, batch_first=True)
        self.proj = nn.Linear(k, k)

    def infer(self, y_seq: torch.Tensor, precision_self: torch.Tensor | None = None) -> torch.Tensor:
        # y_seq: [B,T,m]; precision_self (unused for simplicity) [B,T,1]
        z, _ = self.gru(y_seq)    # [B,T,k]
        return self.proj(z).tanh()
