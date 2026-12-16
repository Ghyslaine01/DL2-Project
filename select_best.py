"""Sélectionne le réseau final et l'exporte dans weights/.

Critère : la configuration complète ayant la meilleure moyenne des scores de validation,
puis la seed médiane (score de validation) de cette configuration.

Utilisation :
    python select_best.py --runs runs --output weights
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from export_official_scores import discover_groups


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def copy_verified(source, target):
    """Copie source vers target (écriture atomique) et vérifie l'empreinte SHA-256."""
    source, target = Path(source), Path(target)
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f'Fichier source vide ou absent : {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256(source)
    if source.resolve() == target.resolve() or (target.is_file() and sha256(target) == digest):
        return digest
    tmp = target.with_name(target.name + '.part')
    tmp.write_bytes(source.read_bytes())
    if sha256(tmp) != digest:
        tmp.unlink()
        raise IOError(f'Vérification de la copie échouée : {target}')
    tmp.replace(target)
    return digest


def export_best(runs, output):
    groups = discover_groups(runs)
    slug, group = max(groups.items(), key=lambda item: np.mean([g['validation'] for g in item[1]]))
    rep = sorted(group, key=lambda g: (g['validation'], g['seed']))[len(group) // 2]
    path, output = Path(rep['path']), Path(output)
    digest = copy_verified(path / 'weights.pt', output / 'best.pt')
    meta = dict(
        config_id=path.parent.name.rsplit('__', 1)[-1],
        configuration=slug,
        selection_metric='mean_validation_score',
        validation_mean=float(np.mean([g['validation'] for g in group])),
        selection_of_seed='median_validation_score',
        seed=int(rep['seed']),
        seed_validation_score=float(rep['validation']),
        seed_official_score=float(rep['official']),
        official_mean=float(np.mean([g['official'] for g in group])),
        source_weights=(Path('runs') / path.parent.name / path.name / 'weights.pt').as_posix(),
        weights_sha256=digest,
        training_args={k: v for k, v in rep['cfg'].items() if k not in ('save_path', 'log_dir')},
    )
    json_write(output / 'best_config.json', meta)
    return meta


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', default='runs')
    p.add_argument('--output', default='weights')
    args = p.parse_args()
    meta = export_best(args.runs, args.output)
    print(f"{meta['configuration']} | seed {meta['seed']} | validation {meta['validation_mean']:.2f} "
          f"| officiel {meta['official_mean']:.2f} -> {Path(args.output) / 'best.pt'}")
