def aggregate(metrics_list):
    out = {}
    for m in metrics_list:
        for k,v in m.items():
            out.setdefault(k, []).append(float(v))
    return {k: sum(v)/len(v) for k,v in out.items()}
