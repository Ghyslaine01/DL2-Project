import hashlib
import json
import multiprocessing as mp
import os
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

IGNORED = {"seed", "save_path", "log_dir", "device", "quiet", "log_every", "eval_every",
           "eval_episodes", "ckpt_steps"}

def defaults():
    import dqn_breakout
    return vars(dqn_breakout.parse_args([]))

def full_config(overrides):
    cfg = defaults()
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"paramètres inconnus : {unknown}")
    cfg.update(overrides)
    return cfg

def config_id(overrides):
    cfg = {k: v for k, v in sorted(full_config(overrides).items()) if k not in IGNORED}
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]

def auto_name(overrides):
    d, parts = defaults(), []
    for k, v in sorted(overrides.items()):
        if k in IGNORED or d.get(k) == v:
            continue
        if k == "double":
            parts.append("B1")
        elif k == "n_step":
            parts.append(f"B4n{v}")
        elif k == "mirror":
            parts.append("mirror")
        elif k == "eps_end":
            parts.append(f"epsEnd{v:.3g}")
        elif k == "eps_decay":
            parts.append(f"epsDecay{int(v) // 1000}k")
        else:
            parts.append(f"{k}{v}")
    return "+".join(parts) or "baseline"

def run_path(root, overrides, seed):
    return os.path.join(root, f"{auto_name(overrides)}__{config_id(overrides)}", f"seed_{seed}")

def read_json(path, name):
    with open(os.path.join(path, name)) as f:
        return json.load(f)

def tune_score(weights, episodes=50, first_index=20_000):

    from evaluate import load_network, play_episode
    from minatar import Environment
    net, env = load_network(weights), Environment("breakout")
    actions = env.minimal_action_set()
    return float(np.mean([play_episode(net, env, actions, first_index + j, 0.05, 10_000)
                          for j in range(episodes)]))

def make_jobs(root, overrides, seeds, device="auto", official=True, tune_episodes=0):
    return [{"root": root, "overrides": dict(overrides), "seed": s, "device": device,
             "official": official, "tune_episodes": tune_episodes} for s in seeds]

def run_complete(path, official=True, tune_episodes=0, checkpoints=(100000, 200000)):
    required = ["weights.pt", "config.json", "done.json", "summary.json", "train.csv", "episodes.csv", "evals.csv", "target.csv"]
    required += [f"ckpt_{step}.pt" for step in checkpoints]
    if official:
        required.append("official_eval.json")
    try:
        if not all(os.path.isfile(os.path.join(path, f)) and os.path.getsize(os.path.join(path, f)) > 0 for f in required):
            return False
        if not all(zipfile.is_zipfile(os.path.join(path, f)) for f in required if f.endswith(".pt")):
            return False
        done = read_json(path, "done.json")
        cfg = read_json(path, "config.json")["args"]
        if official:
            record = read_json(path, "official_eval.json")
            scores = np.asarray(record["scores"], dtype=float)
            if scores.shape != (100,) or not np.isfinite(scores).all() or not np.isclose(scores.mean(), record["mean"], rtol=0, atol=1e-8) or not np.isclose(scores.mean(), done["official_mean"], rtol=0, atol=1e-8) or not np.isfinite(done["validation_mean"]):
                return False
        if tune_episodes and not np.isfinite(done["tune_score"]):
            return False
        return isinstance(cfg, dict)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def job_complete(job):
    cfg = full_config(job["overrides"])
    steps = tuple(int(s) for s in str(cfg["ckpt_steps"]).split(",") if s.strip() and int(s) <= cfg["total_steps"])
    path = run_path(job["root"], job["overrides"], job["seed"])
    if not run_complete(path, job["official"], job["tune_episodes"], steps):
        return False
    saved = read_json(path, "config.json")["args"]
    return saved.get("seed") == job["seed"] and all(saved.get(k) == v for k, v in cfg.items() if k not in IGNORED)


def run_one(job):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import dqn_breakout as D
    path = run_path(job["root"], job["overrides"], job["seed"])
    if job_complete(job):
        return path, "cache"
    if os.path.exists(os.path.join(path, "done.json")):
        os.remove(os.path.join(path, "done.json"))
    os.makedirs(path, exist_ok=True)
    args = D.parse_args([])
    for k, v in job["overrides"].items():
        setattr(args, k, v)
    args.seed, args.device, args.quiet = job["seed"], job["device"], True
    args.save_path, args.log_dir = os.path.join(path, "weights.pt"), path
    t0 = time.time()
    try:
        D.main(args)
        done = {"minutes": (time.time() - t0) / 60}
        if job["official"]:
            from evaluate import evaluate
            res = evaluate(args.save_path)
            with open(os.path.join(path, "official_eval.json"), "w") as f:
                json.dump(res, f)
            done["official_mean"] = res["mean"]
            done["validation_mean"] = tune_score(args.save_path, 50, first_index=40_000)
        if job["tune_episodes"]:
            done["tune_score"] = tune_score(args.save_path, job["tune_episodes"])
        with open(os.path.join(path, "done.json.part"), "w") as f:
            json.dump(done, f)
        os.replace(os.path.join(path, "done.json.part"), os.path.join(path, "done.json"))
        if os.path.isfile(os.path.join(path, "error.txt")):
            os.remove(os.path.join(path, "error.txt"))
        return path, "ok"
    except Exception:
        with open(os.path.join(path, "error.txt"), "w") as f:
            f.write(traceback.format_exc())
        return path, "erreur"

def run_many(jobs, n_workers):
    todo, seen = [], set()
    for j in jobs:
        p = run_path(j["root"], j["overrides"], j["seed"])
        if p not in seen and not job_complete(j):
            seen.add(p); todo.append(j)
    if not todo:
        return []
    print(f"{len(todo)} run(s) à lancer, {min(n_workers, len(todo))} en parallèle", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=min(n_workers, len(todo)),
                             mp_context=mp.get_context("spawn")) as ex:
        futures = [ex.submit(run_one, j) for j in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            path, status = fut.result()
            out.append((path, status))
            print(f"  [{k}/{len(todo)}] {status:6s} {os.path.relpath(path, todo[0]['root'])}", flush=True)
    errors = [p for p, s in out if s == "erreur"]
    if errors:
        raise RuntimeError(f"Runs échoués (voir error.txt) : {errors}")
    return out
