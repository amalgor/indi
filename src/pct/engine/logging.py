import json, os, time

class JSONLLogger:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, 'log.jsonl')

    def log(self, record: dict):
        rec = {"t": time.time(), **record}
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + "\n")
