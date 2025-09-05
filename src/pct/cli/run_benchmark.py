import argparse, torch
from ..engine.registry import MODEL_REG, RENDER_REG, ATTR_REG, AVAIL_REG, TASK_REG
from ..benches.datasets.loaders import make_loader
from ..engine.train import train_loop
from ..engine.logging import JSONLLogger
from ..engine.seed import set_seed

import torch.nn as nn

class SimpleI(nn.Module):
    """
    Minimal policy: map y -> I in [0,1] via a tiny conv over features then sigmoid.
    """
    def __init__(self, m, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(m, hidden), nn.ReLU(),
            nn.Linear(hidden, 1), nn.Sigmoid()
        )
    def forward(self, y):
        # y: [B,T,m] -> per-step I
        B,T,m = y.shape
        out = self.net(y.view(B*T, m)).view(B,T,1)
        return out

class ConstantI(nn.Module):
    """
    Returns a constant intensity I in [0,1] regardless of input.
    Useful for ablations like I≡0 (no attribution) or I≡1 (max attribution).
    """
    def __init__(self, value: float):
        super().__init__()
        self.register_buffer('val', torch.tensor(float(value)))
    def forward(self, y):
        B,T,_ = y.shape
        return self.val.expand(B,T,1).clamp(0,1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--steps_per_epoch', type=int, default=100)
    ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--m', type=int, default=8)
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--logdir', default='runs/T1')
    # Attribution/ablation controls
    ap.add_argument('--alpha', type=float, default=1.0, help='SelfGate alpha (>=0)')
    ap.add_argument('--I_const', type=float, default=None, help='If set, use constant I in [0,1] instead of learned policy')
    # Loss weights
    ap.add_argument('--lam1', type=float, default=1.0)
    ap.add_argument('--lam2', type=float, default=0.5)
    ap.add_argument('--lam3', type=float, default=1.0)
    ap.add_argument('-p', type=int, default=2, help='Exponent for reactivity term')
    args = ap.parse_args()

    set_seed(1337)
    device = args.device

    loader = make_loader(T=args.T, m=args.m, device=device)
    model = MODEL_REG['ssm'](m=args.m, k=args.k).to(device)
    renderer = RENDER_REG['linear'](k=args.k, d=args.d).to(device)
    attrib = ATTR_REG['gate'](alpha=args.alpha).to(device)
    avail = AVAIL_REG['ms_complexity']().to(device)
    task = TASK_REG['T1'](k=args.k, d=args.d)
    if args.I_const is not None:
        policy_I = ConstantI(args.I_const).to(device)
        logdir = f"{args.logdir}_I{args.I_const:.2f}"
    else:
        policy_I = SimpleI(m=args.m).to(device)
        logdir = args.logdir

    logger = JSONLLogger(logdir)

    lam = {"lam1": args.lam1, "lam2": args.lam2, "lam3": args.lam3, "p": args.p}
    for info in train_loop(loader, model, renderer, attrib, avail, task, policy_I, device=device, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, lam=lam):
        logger.log({"epoch": info['epoch'], **info['last']})
        print(f"[epoch {info['epoch']}] loss={info['last']['loss']:.4f} acc={info['last']['acc']:.3f} I={info['last']['I']:.3f} P={info['last']['P']:.3f}")

if __name__ == '__main__':
    main()
