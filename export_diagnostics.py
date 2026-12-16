"""Export readable CSVs from the trusted, existing diagnostic caches."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from export_official_scores import discover_groups
from analysis import cached_diag


def export_diagnostics(runs, cache, output):
    groups = discover_groups(runs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    aggregate = []
    for group in groups.values():
        config = Path(group[0]['path']).parent.name
        folder = output / 'diagnostics' / config
        folder.mkdir(parents=True, exist_ok=True)
        qrows, erows, drows, gaprows, summaries, qs, gs = [], [], [], [], [], [], []
        for run in sorted(group, key=lambda g: g['seed']):
            seed = run['seed']
            p = Path(cache) / config / f'seed_{seed}' / 'diag_final_100.pkl'
            if not p.is_file():
                raise FileNotFoundError(p)
            d = cached_diag(run, 100, cache)
            if d is None:
                raise ValueError(f'Unverified or stale cache: {p}. Regenerate diagnostics with the experiment notebook.')
            a = d['arrays']
            q, g, dist, gaps = (np.asarray(a[k]) for k in ('Qsa','G','D','action_gaps'))
            scores, sides, delays = (np.asarray(a[k]) for k in ('scores','sides','delays'))
            if not (q.ndim == g.ndim == dist.ndim == gaps.ndim == 1 and len(q)==len(g)==len(dist)>0):
                raise ValueError(f'Inconsistent diagnostic arrays: {p}')
            if len(scores)!=100 or len(sides)!=100 or not np.isfinite(q).all() or not np.isfinite(g).all():
                raise ValueError(f'Invalid diagnostic episodes or values: {p}')
            qs.append(q); gs.append(g)
            err = q-g
            qrows.append(pd.DataFrame(dict(seed=seed, observation=np.arange(len(q)), Qsa=q.astype(float), G=g, D=dist, error=err, absolute_error=np.abs(err))))
            gaprows.append(pd.DataFrame(dict(seed=seed, observation=np.arange(len(gaps)), action_gap=gaps.astype(float))))
            erows.append(pd.DataFrame(dict(seed=seed, episode=np.arange(1,101), score=scores, side=sides)))
            drows.append(pd.DataFrame(dict(seed=seed, observation=np.arange(len(delays)), reward_delay=delays)))
            summaries.append(dict(seed=seed, **d['summary']))
        for name, frames in [('q_returns',qrows),('diagnostic_episodes',erows),('reward_delays',drows),('action_gaps',gaprows)]:
            pd.concat(frames, ignore_index=True).to_csv(folder/f'{name}.csv', index=False, float_format='%.17g')
        pd.DataFrame(summaries).to_csv(folder/'summary_by_seed.csv', index=False, float_format='%.17g')
        q,g = np.concatenate(qs),np.concatenate(gs)
        err=q-g
        aggregate.append(dict(config=config,episodes=100*len(group),observations=len(q),bias=err.mean(),mae=np.abs(err).mean(),corr=np.corrcoef(q,g)[0,1]))
    frame = pd.DataFrame(aggregate).sort_values('config')
    frame.to_csv(output/f'diagnostics_all_{len(groups)}.csv', index=False)
    return frame


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',required=True);p.add_argument('--cache',required=True);p.add_argument('--output',required=True)
    args=p.parse_args(); print(export_diagnostics(args.runs,args.cache,args.output).to_string(index=False))
