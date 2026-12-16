import os
from IPython.display import display
import numpy as np, pandas as pd, torch  # noqa: F401  (np et pd sont utilisés par le notebook via import *)
import matplotlib.pyplot as plt
import runner as R, analysis as A
from visualization.official_scores import export_stage_scores

SEEDS = list(range(7))
TUNE_SEEDS = [100, 101, 102]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_WORKERS = 1 if DEVICE == "cuda" else min(2, os.cpu_count() or 1)
TOTAL = 300_000
RUNS = os.environ.get("DL2_RUNS", "runs")
FIG_DIR = os.environ.get("DL2_FIGURES", "results")
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

BASE, B1, B4, MIRROR = {}, {"double": True}, {"n_step": 5}, {"mirror": True}

def run_all(list_overrides, seeds=SEEDS, root=RUNS, n_workers=None, **kw):
    jobs = [j for ov in list_overrides for j in R.make_jobs(root, ov, seeds, DEVICE, **kw)]
    if os.environ.get("DL2_TRAIN_MISSING", "0") != "1":
        missing = [R.run_path(j["root"], j["overrides"], j["seed"]) for j in jobs if not R.job_complete(j)]
        if missing:
            raise RuntimeError(f"{len(missing)} runs manquants. Activer DL2_TRAIN_MISSING=1 pour les entraîner : {missing[:3]}")
        return []
    return R.run_many(jobs, n_workers or N_WORKERS)

def load(overrides, seeds=SEEDS, root=RUNS):
    group = A.load_group(root, overrides, seeds)
    if sorted(g["seed"] for g in group) != sorted(seeds):
        raise RuntimeError(f"Seeds manquantes : {overrides}")
    return group

def output_path(name, ext):
    from pathlib import Path
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or len(relative.parts) != 2:
        raise ValueError(f"Expected stage/filename: {name}")
    path = Path(FIG_DIR) / relative.parent / f"{relative.name}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def remove_titles(fig):
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    for ax in fig.axes:
        for loc in ('left', 'center', 'right'):
            ax.set_title('', loc=loc)


def save(fig, name):
    remove_titles(fig)
    fig.tight_layout()
    fig.savefig(output_path(name, 'png'), bbox_inches='tight', dpi=300, facecolor='white')
    plt.show()
    plt.close(fig)

def save_panels(fig, names):
    remove_titles(fig)
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes = list(fig.axes)
    primary = [ax for ax in axes if ax.get_label() != '<colorbar>']
    if len(primary) != len(names):
        raise ValueError(f"Expected {len(names)} panels, got {len(primary)}")
    from matplotlib.transforms import Bbox
    for ax, name in zip(primary, names):
        boxes = [ax.get_tightbbox(renderer)]
        for colorbar in getattr(ax, '_colorbars', []):
            boxes.append(colorbar.get_tightbbox(renderer))
        bbox = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(.12)
        fig.savefig(output_path(name, 'png'), bbox_inches=bbox, dpi=300, facecolor='white')
    plt.show()
    plt.close(fig)

def curves(ax, groups, col, table="evals", title="", ylabel="", seeds=False):
    for name, g in groups.items():
        x, M = A.eval_matrix(g, col) if table == "evals" else A.binned_matrix(g, col, table)
        if len(M):
            A.plot_band(ax, x, M, name, show_seeds=seeds)
    ax.set_xlabel("pas d'environnement"); ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)

def export_scores(groups, stage, plot_labels=None):
    return export_stage_scores(groups, os.path.join(FIG_DIR, stage), plot_labels)

def show_compare(pairs):
    rows = {}
    for name, (da, db) in pairs.items():
        (a, b), _ = A.paired_arrays(da, db)
        rows[name] = A.compare(a, b)
    df = pd.DataFrame(rows).T
    display(df.round(3))
    return df

print(DEVICE, "| runs en parallèle :", N_WORKERS, "| dossier des runs :", RUNS)
