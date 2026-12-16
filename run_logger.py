import os, json, csv, subprocess, time
import numpy as np
import torch
def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None

def cpu_state_dict(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

class RunLogger:

    def __init__(self, log_dir, args):
        self.dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.tables = {"episodes": [], "train": [], "target": [], "evals": []}
        meta = {"args": vars(args), "torch": torch.__version__, "cuda": torch.cuda.is_available(),
                "git_commit": _git_commit(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(os.path.join(log_dir, "config.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def add(self, table, **row):
        self.tables[table].append({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                                   for k, v in row.items()})

    def flush(self):
        for name, rows in self.tables.items():
            if not rows:
                continue
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(self.dir, f"{name}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)

    def close(self, **summary):
        self.flush()
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
