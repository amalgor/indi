import argparse, json, os
from typing import List, Dict, Any

def load_log(logdir: str) -> List[Dict[str, Any]]:
    path = os.path.join(logdir, 'log.jsonl')
    stats = []
    if not os.path.exists(path):
        return stats
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                stats.append(json.loads(line))
            except Exception:
                pass
    return stats

def summarize(stats: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not stats:
        return {"epochs": 0}
    losses = [s.get('loss') for s in stats if 'loss' in s]
    accs = [s.get('acc') for s in stats if 'acc' in s]
    Is = [s.get('I') for s in stats if 'I' in s]
    Ps = [s.get('P') for s in stats if 'P' in s]
    def trend(xs):
        if not xs: return None
        inc = sum(1 for i in range(1,len(xs)) if xs[i] >= xs[i-1])
        dec = sum(1 for i in range(1,len(xs)) if xs[i] <= xs[i-1])
        return {
            'first': xs[0], 'last': xs[-1],
            'best': max(xs) if xs else None,
            'worst': min(xs) if xs else None,
            'delta': xs[-1] - xs[0],
            'mono_up_frac': inc / max(1, len(xs)-1),
            'mono_dn_frac': dec / max(1, len(xs)-1),
        }
    return {
        'epochs': len(stats),
        'loss': trend(losses),
        'acc': trend(accs),
        'I': trend(Is),
        'P': trend(Ps),
    }

def format_summary(name: str, summ: Dict[str, Any]) -> str:
    if not summ or summ.get('epochs',0)==0:
        return f"## {name}\n\nNo logs found.\n"
    def fmt(t):
        if t is None: return "n/a"
        return f"first={t['first']:.4f}, last={t['last']:.4f}, Δ={t['delta']:.4f}, best={t['best']:.4f}"
    lines = [
        f"## {name}",
        f"- epochs: {summ['epochs']}",
        f"- loss: {fmt(summ['loss'])}",
        f"- acc:  {fmt(summ['acc'])}",
        f"- I:    {fmt(summ['I'])}",
        f"- P:    {fmt(summ['P'])}",
        "",
    ]
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logdirs', nargs='+', help='One or more run directories containing log.jsonl')
    ap.add_argument('--out', default='comparison_T1.md')
    args = ap.parse_args()

    parts = ["# T1 Comparison\n"]
    for d in args.logdirs:
        name = os.path.basename(d.rstrip('/'))
        summ = summarize(load_log(d))
        parts.append(format_summary(name, summ))
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write("\n".join(parts))
    print(f"Saved {args.out}")

if __name__ == '__main__':
    main()

