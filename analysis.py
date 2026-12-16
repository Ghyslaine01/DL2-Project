import hashlib
import itertools
import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd
import torch

from runner import run_path

TOTAL_STEPS = 300_000

def _read_json(path):
    with open(path) as f:
        return json.load(f)

def load_group(root, overrides, seeds):
    group, missing = [], []
    for seed in seeds:
        p = run_path(root, overrides, seed)
        if not os.path.exists(os.path.join(p, "done.json")):
            missing.append(seed)
            continue
        g = {"seed": seed, "path": p, "cfg": _read_json(os.path.join(p, "config.json"))["args"]}
        for t in ("evals", "episodes", "train", "target"):
            f = os.path.join(p, f"{t}.csv")
            g[t] = pd.read_csv(f) if os.path.exists(f) else None
        f = os.path.join(p, "official_eval.json")
        g["official"] = _read_json(f)["mean"] if os.path.exists(f) else np.nan
        group.append(g)
    if missing:
        print(f"[load_group] {overrides} : seeds manquantes {missing}")
    return group

def boot_ci(x, n=10_000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))

def official_array(group):
    return np.array([g["official"] for g in group], dtype=float)

def by_seed(group, fn=lambda g: g["official"]):
    return {g["seed"]: fn(g) for g in group}

def paired_arrays(*dicts):
    common = sorted(set.intersection(*[set(d) for d in dicts]))
    return [np.array([d[s] for s in common], dtype=float) for d in dicts], common

def signflip_p(d):
    d = np.asarray(d, float)
    if len(d) <= 14:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(d))))
    else:
        signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(20_000, len(d)))
    null = (signs * d).mean(axis=1)
    return float(np.mean(np.abs(null) >= abs(d.mean()) - 1e-12))

def compare(a, b):

    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    lo, hi = boot_ci(d)
    p_imp = float(np.mean((b[:, None] > a[None, :]) + 0.5 * (b[:, None] == a[None, :])))
    return {"A": a.mean(), "B": b.mean(), "B−A": d.mean(), "IC95 bas": lo, "IC95 haut": hi,
            "p (permutation)": signflip_p(d), "P(B>A)": p_imp, "n seeds": len(d)}

def holm(pvals):
    p = np.asarray(pvals, float)
    order, m = np.argsort(p), len(p)
    adj, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

def eval_matrix(group, col):
    steps, rows = None, []
    for g in group:
        df = g["evals"]
        if df is None or col not in df.columns:
            continue
        s = df.drop_duplicates("step").set_index("step")[col].astype(float)
        if steps is None:
            steps = s.index.values
        rows.append(s.reindex(steps).values)
    return steps, np.array(rows)

def binned_matrix(group, col, table, bin_size=10_000):
    edges = np.arange(0, TOTAL_STEPS + bin_size, bin_size)
    rows = []
    for g in group:
        df = g[table]
        if df is None or col not in df.columns:
            continue
        idx = np.clip(np.searchsorted(edges, df["step"].values, side="left") - 1, 0, len(edges) - 2)
        sums = np.bincount(idx, weights=df[col].astype(float).values, minlength=len(edges) - 1)
        cnts = np.bincount(idx, minlength=len(edges) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rows.append(sums / cnts)
    return edges[1:], np.array(rows)

def plot_band(ax, x, M, label, color=None, show_seeds=False):
    M = np.atleast_2d(np.asarray(M, float))
    mean = np.nanmean(M, axis=0)
    ci = np.array([boot_ci(M[:, j]) for j in range(M.shape[1])])
    line, = ax.plot(x, mean, label=f"{label} ({M.shape[0]} seeds)", color=color)
    ax.fill_between(x, ci[:, 0], ci[:, 1], color=line.get_color(), alpha=0.2, lw=0)
    if show_seeds:
        for row in M:
            ax.plot(x, row, color=line.get_color(), alpha=0.15, lw=0.7)
    return line

def plot_paired(ax, named, ylabel="score officiel (100 épisodes)"):
    names = list(named)
    arrs, common = paired_arrays(*[named[n] for n in names])
    M, x = np.vstack(arrs), np.arange(len(names))
    for j in range(M.shape[1]):
        ax.plot(x, M[:, j], color="grey", alpha=0.35, marker="o", ms=3, lw=0.8)
    means = M.mean(1)
    cis = np.array([boot_ci(row) for row in M])
    ax.errorbar(x, means, yerr=[means - cis[:, 0], cis[:, 1] - means], fmt="D", color="black",
                capsize=5, zorder=5, label="moyenne ± IC95 bootstrap")
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return M, common

def auc(g, col="score"):

    return float(g["evals"][col].mean())

def steps_to(g, threshold, col="score"):
    df = g["evals"]
    smooth = df[col].rolling(3, min_periods=1).mean()
    hit = df["step"][smooth >= threshold]
    return float(hit.iloc[0]) if len(hit) else np.inf

def late_slope(g, start=200_000, col="score"):
    df = g["evals"][g["evals"]["step"] >= start]
    return float(np.polyfit(df["step"] / 1e5, df[col], 1)[0])

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _diagnostic_fingerprint(g, n_episodes, cache_root):
    from pathlib import Path
    weights = Path(g["path"]) / "weights.pt"
    cache = Path(cache_root) / weights.parent.parent.name / weights.parent.name / f"diag_final_{n_episodes}.pkl"
    fingerprint = {"weights_sha256": _sha256(weights), "gamma": g["cfg"]["gamma"], "episodes": n_episodes, "protocol": 1}
    return weights, cache, fingerprint


def cached_diag(g, n_episodes=100, cache_root=None):
    from pathlib import Path
    cache_root = Path(cache_root or os.environ.get("DL2_DIAGNOSTICS", "_diagnostics_cache"))
    weights, cache, fingerprint = _diagnostic_fingerprint(g, n_episodes, cache_root)
    meta = cache.with_suffix(".json")
    if not cache.is_file():
        return None
    if meta.is_file():
        try:
            record = _read_json(meta)
            if record != {**fingerprint, "cache_sha256": _sha256(cache)}:
                return None
        except (OSError, ValueError):
            return None
    else:
        manifest = cache_root.parent / "copy_manifest.csv"
        if not manifest.is_file():
            return None
        hashes = pd.read_csv(manifest).set_index("path")["sha256"]
        wkey = (Path("runs") / weights.parent.parent.name / weights.parent.name / "weights.pt").as_posix()
        ckey = (Path("_diagnostics_cache") / cache.relative_to(cache_root)).as_posix()
        if hashes.get(wkey) != fingerprint["weights_sha256"] or hashes.get(ckey) != _sha256(cache):
            return None
    with cache.open("rb") as f:
        return pickle.load(f)


def final_diag(g, n_episodes=100):
    from pathlib import Path
    cache_root = Path(os.environ.get("DL2_DIAGNOSTICS", "_diagnostics_cache"))
    cached = cached_diag(g, n_episodes, cache_root)
    if cached is not None:
        return cached
    weights, cache, fingerprint = _diagnostic_fingerprint(g, n_episodes, cache_root)
    from evaluate import load_network
    from diagnostics import rollout_episodes, summarize
    net = load_network(str(weights))
    out = summarize(rollout_episodes(net, n_episodes=n_episodes), g["cfg"]["gamma"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".pkl.part")
    with tmp.open("wb") as f:
        pickle.dump(out, f)
    tmp.replace(cache)
    meta = cache.with_suffix(".json")
    tmp = meta.with_suffix(".json.part")
    tmp.write_text(json.dumps({**fingerprint, "cache_sha256": _sha256(cache)}))
    tmp.replace(meta)
    return out

def bias_by_d(diags, ks):
    rows = []
    for d in diags:
        err, D = d["arrays"]["Qsa"] - d["arrays"]["G"], d["arrays"]["D"]
        rows.append([err[D == k].mean() if np.any(D == k) else np.nan for k in ks])
    return np.array(rows)

def factorial_effects(cells, names):

    keys = list(cells)
    arrs, _ = paired_arrays(*[cells[k] for k in keys])
    Y = dict(zip(keys, arrs))
    rows = {}
    for order in (1, 2, 3):
        for combo in itertools.combinations(range(3), order):
            contrast = sum(np.prod([1 if k[i] else -1 for i in combo]) * Y[k] for k in keys)
            eff = contrast / 2 ** (3 - order)
            lo, hi = boot_ci(eff)
            rows[" × ".join(names[i] for i in combo)] = {
                "effet": eff.mean(), "IC95 bas": lo, "IC95 haut": hi, "p (permutation)": signflip_p(eff)}
    return pd.DataFrame(rows).T
