import argparse, json, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logdir')
    ap.add_argument('--out', default='report_T1.md')
    args = ap.parse_args()
    log_path = os.path.join(args.logdir, 'log.jsonl')
    stats = []
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            stats.append(json.loads(line))
    if not stats:
        print("No logs found."); return
    last = stats[-1]
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(f"# T1 Report\n\nLast epoch: {last.get('epoch')}\n\n")
        f.write(f"- loss: {last.get('loss')}\n- acc: {last.get('acc')}\n- I: {last.get('I')}\n- P: {last.get('P')}\n")
    print(f"Saved {args.out}")

if __name__ == '__main__':
    main()
