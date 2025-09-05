import torch

def precision_conflict_batch(batch_size: int, T: int, m: int, device='cpu'):
    """
    Generates a batch with a latent self/other probe channel that flips with probability p_conflict.
    y: [B,T,m], targets: dict with 'self_label' [B,T,1]
    """
    p_conflict = 0.2
    # latent source signal s in {-1, +1}
    s = torch.sign(torch.randn(batch_size, T, 1, device=device))
    # conflict mask
    flip = (torch.rand(batch_size, T, 1, device=device) < p_conflict).float()
    label = (0.5*(s*(1-2*flip)+1.0))  # map {-1,+1} to {0,1}, flipped by mask
    # observations: s drives first channel; others are noise
    y = torch.randn(batch_size, T, m, device=device)*0.5
    y[:,:,0:1] += 0.8*s + 0.2*torch.randn_like(s)  # informative channel
    # add distractor drift
    drift = torch.sin(torch.linspace(0, 6.28, T, device=device)).view(1,T,1)
    y[:,:,1:3] += drift
    targets = {"self_label": label}
    return {"y": y, "targets": targets}
