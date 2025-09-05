import torch
from torch import optim
from ..core.losses import D_total

def train_loop(loader, model, renderer, attrib, avail, task, policy_I, device='cpu', epochs=2, steps_per_epoch=100, lam=None):
    opt = optim.Adam(list(model.parameters()) + list(renderer.parameters()) + list(attrib.parameters()) + list(task.parameters()), lr=3e-4)
    metrics_hist = []
    for ep in range(epochs):
        for step, batch in zip(range(steps_per_epoch), loader):
            y = batch["y"].to(device)
            targets = {k: v.to(device) for k,v in batch["targets"].items()}
            # sample intensity (simple heuristic policy: learnable scalar in [0,1])
            I = policy_I(y).clamp(0,1)                               # [B,T,1]
            gI = attrib.precision(I)
            z = model.infer(y, precision_self=gI)                    # [B,T,k]
            C = renderer(z)                                          # [B,T,d]
            C_tilde = attrib.gate(C, I)                              # [B,T,d]
            A = avail.proxy(y); P_hat = avail.estimate(A)            # [B,T,1]
            task_loss, tmetrics = task.loss(z, C_tilde, targets)     # [B]
            D = D_total(I, C_tilde, task_loss, **(lam or {"lam1":1.0,"lam2":0.5,"lam3":1.0,"p":2}))
            opt.zero_grad(); D.backward(); opt.step()
            metrics_hist.append({"loss": float(D.item()), "acc": tmetrics["acc"], "P": float(P_hat.mean().item()), "I": float(I.mean().item())})
        yield {"epoch": ep, "last": metrics_hist[-1]}
