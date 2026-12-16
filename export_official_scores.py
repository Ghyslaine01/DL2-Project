"""Regenerate official-score CSVs and seed boxplots without MinAtar or training."""
import argparse
import json
from pathlib import Path
import numpy as np
from visualization.official_scores import configuration_slug, export_stage_scores, SEEDS


def discover_groups(root):
    groups = {}
    for folder in sorted(Path(root).glob('*__*')):
        if not folder.is_dir():
            continue
        paths = [folder / f'seed_{s}' for s in SEEDS]
        if not all(all((p/f).is_file() for f in ('done.json','config.json','official_eval.json')) for p in paths):
            print(f'Configuration incomplete, skipped: {folder.name}')
            continue
        group = []
        for seed, p in zip(SEEDS, paths):
            cfg = json.loads((p/'config.json').read_text())['args']
            if cfg['seed'] != seed:
                raise ValueError(f'Seed mismatch: {p}')
            official = json.loads((p/'official_eval.json').read_text())['mean']
            done = json.loads((p/'done.json').read_text())
            if not np.isclose(official, done['official_mean'], rtol=0, atol=1e-8):
                raise ValueError(f'Official mean mismatch: {p}')
            group.append(dict(seed=seed, path=str(p), cfg=cfg, official=official,
                              validation=done['validation_mean']))
        slug = configuration_slug(group[0]['cfg'])
        if any(configuration_slug(g['cfg']) != slug for g in group):
            raise ValueError(f'Configuration mismatch: {folder}')
        if slug in groups:
            raise ValueError(f'Multiple folders for {slug}; select a single experiment set')
        groups[slug] = group
    return groups


def export_all(root, output):
    groups = discover_groups(root)
    def stage(name, spec, plot_slugs):
        named = {label: groups[slug] for slug,label in spec}
        labels = [label for slug,label in spec if slug in plot_slugs]
        return export_stage_scores(named, Path(output)/name, labels)
    b, d, n5, n2, e = 'baseline','double_dqn','n_step_5','n_step_2','epsilon_optimized'
    ne, de, dn, dne = 'n_step_2_epsilon_optimized','double_dqn_epsilon_optimized','double_dqn_n_step_2','double_dqn_n_step_2_epsilon_optimized'
    m, em, nm, nem, dnem = 'mirror','epsilon_optimized_mirror','n_step_2_mirror','n_step_2_epsilon_optimized_mirror','double_dqn_n_step_2_epsilon_optimized_mirror'
    factor = [(b,'baseline'),(e,'ε*'),(n2,'n=2'),(ne,'n=2 + ε*'),(d,'B1'),(de,'B1 + ε*'),(dn,'B1 + n=2'),(dne,'B1 + n=2 + ε*')]
    mirror = factor[:4]+[(m,'baseline + miroir'),(em,'ε* + miroir'),(nm,'n=2 + miroir'),(nem,'n=2 + ε* + miroir')]
    stage('00_baseline',[(b,'baseline')],[b])
    stage('01_double_dqn',[(b,'DQN'),(d,'Double DQN')],[d])
    stage('02_nstep',[(b,'DQN'),(d,'Double DQN'),(n5,'n=5')],[n5])
    stage('03_optuna_epsilon',[(b,'baseline'),(e,'epsilon optimisé')],[e])
    stage('04_optuna_n',[(b,'n=1'),(n5,'n=5'),(n2,'n=2 (retenu)')],[n2])
    stage('05_factorial',factor,[ne,de,dn,dne])
    stage('06_mirror',mirror,[m,em,nm,nem])
    final = [(b,'baseline'),(d,'B1'),(n5,'B4 n=5')]+[x for x in factor if x[0] not in (b,d)]+mirror[4:]
    if dnem in groups:
        final.append((dnem,'B1 + n=2 + ε* + miroir'))
    best = max((s for s,_ in final),key=lambda s:np.mean([g['validation'] for g in groups[s]]))
    stage('07_final',final,[b,best])
    if dnem in groups:
        stage('08_double_mirror',[(nem,'Sans Double DQN'),(dnem,'Avec Double DQN')],[nem,dnem])
    print(f'{len(final)} complete configurations; selected by validation: {best}')
    return groups


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    export_all(args.runs,args.output)
