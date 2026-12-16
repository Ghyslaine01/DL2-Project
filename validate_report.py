"""Validate the report exports against the existing official episode JSON files."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from export_official_scores import discover_groups
from visualization.official_scores import read_official_group


def validate(runs, output):
    output = Path(output)
    groups = discover_groups(runs)
    raw = {read_official_group(g)[0]: read_official_group(g)[2] for g in groups.values()}
    csvs = sorted(output.glob('*/official_scores_by_episode.csv'))
    if len(csvs) != (9 if len(raw)==14 else 8):
        raise ValueError(f'Unexpected stage count: {len(csvs)}')
    seen = set()
    for path in csvs:
        episodes = pd.read_csv(path, dtype={'config_id':str})
        summary = pd.read_csv(path.with_name('official_scores_by_seed.csv'), dtype={'config_id':str})
        for cid, frame in episodes.groupby('config_id'):
            frame = frame.sort_values('episode')
            if frame.episode.tolist() != list(range(1,101)):
                raise ValueError(f'Missing official episodes: {path} {cid}')
            values = frame[[f'seed_{s}' for s in range(7)]].to_numpy().T
            np.testing.assert_array_equal(values,raw[cid])
            sub=summary[summary.config_id==cid].sort_values('seed')
            if sub.seed.tolist()!=list(range(7)) or not (sub.episodes==100).all():
                raise ValueError(f'Missing seeds: {path} {cid}')
            for col, expected in [('mean',values.mean(1)),('sd',values.std(1,ddof=1)),('minimum',values.min(1)),('q1',np.percentile(values,25,axis=1)),('median',np.median(values,axis=1)),('q3',np.percentile(values,75,axis=1)),('maximum',values.max(1))]:
                np.testing.assert_allclose(sub[col].to_numpy(),expected,rtol=0,atol=1e-8)
            seen.add(cid)
    final=pd.read_csv(output/'07_final/official_scores_by_episode.csv',dtype={'config_id':str})
    if set(final.config_id)!=set(raw) or seen!=set(raw):
        raise ValueError('Missing configurations in final score export')
    pngs=list(output.glob('*/*.png')); pdfs=list(output.rglob('*.pdf'))
    if len(raw) == 14 and len(pngs) != 72:
        raise ValueError(f'Expected 72 PNGs, got {len(pngs)}')
    if pdfs:
        raise ValueError(f'PDF files found in clean report: {pdfs[:3]}')
    for path in pngs:
        with Image.open(path) as im:
            dpi=im.info.get('dpi',(0,0))
            if im.format!='PNG' or abs(dpi[0]-300)>1 or abs(dpi[1]-300)>1:
                raise ValueError(f'Incorrect PNG format/resolution: {path} ({dpi})')
            im.verify()
    boxplots=[p for p in pngs if p.name.startswith('official_scores_boxplot') and p.name!='official_scores_boxplot_pooled.png']
    if len(boxplots)<len(raw):
        raise ValueError('Missing per-seed boxplots')
    status=dict(status='PASS',scope='official scores, descriptive statistics and PNG exports; no new simulator or training test',configurations=len(raw),training_seeds=7,official_episodes_per_seed=100,unique_official_scores=len(raw)*700,stage_count=len(csvs),png_count=len(pngs),seed_boxplot_count=len(boxplots),pdf_count=len(pdfs))
    print(json.dumps(status,indent=2))
    return status

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();validate(args.runs,args.output)
