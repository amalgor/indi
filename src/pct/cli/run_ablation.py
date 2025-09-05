import argparse, torch
from ..engine.registry import MODEL_REG, RENDER_REG, ATTR_REG, AVAIL_REG, TASK_REG
from ..benches.datasets.loaders import make_loader
from ..engine.train import train_loop
from ..engine.logging import JSONLLogger
from ..engine.seed import set_seed
from .run_benchmark import SimpleI, ConstantI

def run_one(tag, device, T, m, k, d, alpha, I_const, epochs, steps_per_epoch, lam, base_logdir):
    loader = make_loader(T=T, m=m, device=device)
    model = MODEL_REG['ssm'](m=m, k=k).to(device)
    renderer = RENDER_REG['linear'](k=k, d=d).to(device)
    attrib = ATTR_REG['gate'](alpha=alpha).to(device)
    avail = AVAIL_REG['ms_complexity']().to(device)
    task = TASK_REG['T1'](k=k, d=d)
    policy_I = ConstantI(I_const).to(device) if I_const is not None else SimpleI(m=m).to(device)
    logdir = f"{base_logdir}/{tag}"
    logger = JSONLLogger(logdir)
    last = None
    for info in train_loop(loader, model, renderer, attrib, avail, task, policy_I, device=device, epochs=epochs, steps_per_epoch=steps_per_epoch, lam=lam):
        last = info['last']
        logger.log({"epoch": info['epoch'], **last})
    return last, logdir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--steps_per_epoch', type=int, default=50)
    ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--m', type=int, default=8)
    ap.add_argument('--k', type=int, default=32)
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--lam1', type=float, default=1.0)
    ap.add_argument('--lam2', type=float, default=0.5)
    ap.add_argument('--lam3', type=float, default=1.0)
    ap.add_argument('-p', type=int, default=2)
    ap.add_argument('--logdir', default='runs/T1/ablations')
    ap.add_argument('--include_learned', action='store_true', help='Also run learned I policy baseline')
    ap.add_argument('--I_list', type=float, nargs='*', default=[1.0], help='Constant-I values to test (e.g., 0.0 1.0)')
    args = ap.parse_args()

    set_seed(1337)
    lam = {"lam1": args.lam1, "lam2": args.lam2, "lam3": args.lam3, "p": args.p}

    results = []
    if args.include_learned:
        last, logdir = run_one(
            tag='learned_I', device=args.device, T=args.T, m=args.m, k=args.k, d=args.d,
            alpha=args.alpha, I_const=None, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
            lam=lam, base_logdir=args.logdir)
        results.append(("learned_I", last, logdir))

    for val in args.I_list:
        tag = f"I_{val:.2f}"
        last, logdir = run_one(
            tag=tag, device=args.device, T=args.T, m=args.m, k=args.k, d=args.d,
            alpha=args.alpha, I_const=val, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
            lam=lam, base_logdir=args.logdir)
        results.append((tag, last, logdir))

    print("Ablation summary (last epoch):")
    for tag, last, logdir in results:
        print(f"- {tag:>10} | loss={last['loss']:.4f} acc={last['acc']:.3f} I={last['I']:.3f} -> {logdir}")

if __name__ == '__main__':
    main()
