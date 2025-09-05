import torch

def reactivity_term(I: torch.Tensor, p: int = 2) -> torch.Tensor:
    return I.pow(p).mean()

def volatility_term(C_tilde: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    var = C_tilde.var(dim=(1,2))  # [B]
    if weights is not None:
        var = (var * weights).sum(dim=-1)
    return var.mean()

def task_term(task_loss: torch.Tensor) -> torch.Tensor:
    return task_loss.mean()

def D_total(I, C_tilde, task_loss, lam1=1.0, lam2=0.5, lam3=1.0, p=2) -> torch.Tensor:
    return lam1*reactivity_term(I, p) + lam2*volatility_term(C_tilde) + lam3*task_term(task_loss)
