"""Exports of the 100 official evaluation episodes per training seed."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SEEDS = tuple(range(7))
N_EPISODES = 100


def configuration_slug(cfg):
    parts = []
    if cfg.get('double', False):
        parts.append('double_dqn')
    if int(cfg.get('n_step', 1)) != 1:
        parts.append(f"n_step_{cfg['n_step']}")
    if cfg.get('eps_end', 0.1) != 0.1 or cfg.get('eps_decay', 100000) != 100000:
        parts.append('epsilon_optimized')
    if cfg.get('mirror', False):
        parts.append('mirror')
    return '_'.join(parts) or 'baseline'


def read_official_group(group):
    runs = {int(g['seed']): g for g in group}
    if len(group) != len(SEEDS) or sorted(runs) != list(SEEDS):
        raise ValueError(f'Expected exactly seeds {SEEDS}, got {sorted(runs)}')
    config_ids = {Path(g['path']).parent.name.rsplit('__', 1)[-1] for g in group}
    if len(config_ids) != 1:
        raise ValueError(f'Mixed configuration IDs: {config_ids}')
    arrays = []
    for seed in SEEDS:
        run = runs[seed]
        path = Path(run['path']) / 'official_eval.json'
        with path.open(encoding='utf-8') as f:
            record = json.load(f)
        values = np.asarray(record['scores'], dtype=float)
        if values.shape != (N_EPISODES,) or not np.isfinite(values).all():
            raise ValueError(f'Expected 100 finite official scores: {path}')
        if not np.isclose(values.mean(), float(record['mean']), rtol=0, atol=1e-8):
            raise ValueError(f'Official mean inconsistent with episode scores: {path}')
        if not np.isclose(values.mean(), float(run['official']), rtol=0, atol=1e-8):
            raise ValueError(f'Group mean inconsistent with episode scores: {path}')
        arrays.append(values)
    return config_ids.pop(), configuration_slug(runs[0]['cfg']), np.stack(arrays)


def score_frames(groups):
    episode_frames, summary_rows, data = [], [], {}
    for label, group in groups.items():
        cid, slug, scores = read_official_group(group)
        if cid in {v[0] for v in data.values()}:
            raise ValueError(f'Duplicate configuration {cid} in export')
        data[label] = (cid, slug, scores)
        frame = pd.DataFrame(scores.T, columns=[f'seed_{s}' for s in SEEDS])
        frame.insert(0, 'episode', np.arange(1, N_EPISODES+1))
        frame.insert(0, 'config_id', cid)
        frame.insert(0, 'configuration', label)
        episode_frames.append(frame)
        for seed, sc in zip(SEEDS, scores):
            q1, median, q3 = np.percentile(sc, [25,50,75])
            summary_rows.append(dict(configuration=label, config_id=cid, seed=seed,
                                     episodes=N_EPISODES, mean=sc.mean(), sd=sc.std(ddof=1),
                                     minimum=sc.min(), q1=q1, median=median, q3=q3,
                                     maximum=sc.max()))
    if not data:
        raise ValueError('No complete official evaluation groups')
    return pd.concat(episode_frames, ignore_index=True), pd.DataFrame(summary_rows), data


def boxplot_seeds(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(SEEDS), N_EPISODES):
        raise ValueError(f'Expected (7, 100), got {scores.shape}')
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    means = scores.mean(axis=1)
    color = '#3674a8'
    ax.boxplot(scores.T, whis=(0, 100), showmeans=True, showfliers=False,
               patch_artist=True, widths=0.56,
               boxprops=dict(facecolor='#dbe8f3', edgecolor=color, linewidth=1.3),
               medianprops=dict(color='#c46a23', linewidth=1.8),
               meanprops=dict(marker='D', markerfacecolor='#233549', markeredgecolor='#233549', markersize=4.5),
               whiskerprops=dict(color=color, linewidth=1.1),
               capprops=dict(color=color, linewidth=1.1))
    ax.set_xticks(np.arange(1, len(SEEDS)+1), [f'Seed {s}\nμ = {v:.2f}' for s,v in zip(SEEDS, means)])
    ax.set_xlabel("Seed d'entraînement")
    ax.set_ylabel('Score officiel par épisode')
    ax.axhline(scores.mean(), color='#66707a', linestyle='--', linewidth=1.15, zorder=0)
    top = float(scores.max())
    span = max(top-float(scores.min()), 1)
    ax.set_ylim(min(0, float(scores.min()))-0.04*span, top+0.16*span)
    for i, sc in enumerate(scores, 1):
        ax.annotate(f'{sc.max():g}', (i, sc.max()), xytext=(0, 4), textcoords='offset points',
                    ha='center', va='bottom', color='#4c5965', fontsize=9)
    handles = [Line2D([0],[0], color='#c46a23', lw=1.8, label='Médiane'),
               Line2D([0],[0], color='#233549', marker='D', linestyle='None', markersize=4.5, label='Moyenne par seed'),
               Line2D([0],[0], color='#66707a', linestyle='--', label=f'Moyenne globale : {scores.mean():.2f}')]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8, frameon=False)
    ax.grid(axis='y', alpha=.28); ax.grid(axis='x', visible=False)
    fig.tight_layout()
    return fig


def export_stage_scores(groups, output_dir, plot_labels=None):
    """Wide episode CSV, per-seed descriptive CSV, and one 7-box plot per selected configuration."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    episode, summary, data = score_frames(groups)
    episode.to_csv(output / 'official_scores_by_episode.csv', index=False)
    summary.to_csv(output / 'official_scores_by_seed.csv', index=False)
    labels = list(data) if plot_labels is None else list(plot_labels)
    for label in labels:
        cid, slug, scores = data[label]
        fig = boxplot_seeds(scores)
        name = 'official_scores_boxplot.png' if output.name == '00_baseline' and slug == 'baseline' else f'official_scores_boxplot_{slug}.png'
        fig.savefig(output / name, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    return summary
