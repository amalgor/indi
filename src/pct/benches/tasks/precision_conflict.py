import torch
import torch.nn as nn
from ...core.losses import D_total

class Task(nn.Module):
    """
    T1: Maintain discrimination of self/other probe under injected label conflicts,
    while reducing (I) and content volatility.
    """
    def __init__(self, k: int, d: int, lam=None):
        super().__init__()
        self.probe = nn.Linear(d, 1)   # predict self_label from content
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
        self.lam = lam or {"lam1":1.0, "lam2":0.5, "lam3":1.0, "p":2}

    def loss(self, z_seq, C_tilde, targets):
        logits = self.probe(C_tilde).squeeze(-1)              # [B,T]
        y = targets["self_label"].squeeze(-1)                 # [B,T]
        loss_t = self.bce(logits, y)
        task_loss = loss_t.mean(dim=1)                        # [B]
        acc = ((torch.sigmoid(logits) > 0.5) == (y>0.5)).float().mean().item()
        return task_loss, {"acc": acc}
