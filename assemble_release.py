"""Assemble an autonomous DL2 release from existing results, without training."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

EXPECTED_IDS = set('1ca7f68a 168eeae6 643dce9c 6c909556 6a0561bc 32930350 a739bc58 4a2c2755 75d93c22 bb93d9f7 5159b1c8 d45a59de f9ced73f 6d4c8c23'.split())
RUN_FILES = ('config.json','done.json','official_eval.json','summary.json','train.csv','episodes.csv','evals.csv','target.csv','weights.pt','ckpt_100000.pt','ckpt_200000.pt')
TUNE_FILES = tuple(f for f in RUN_FILES if f!='official_eval.json')
STAGES = ('00_baseline','01_double_dqn','02_nstep','03_optuna_epsilon','04_optuna_n','05_factorial','06_mirror','07_final','08_double_mirror')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)


def copy_verified(source, target):
    source,target=Path(source),Path(target)
    size=source.stat().st_size
    if not size:
        raise ValueError(f'Empty source: {source}')
    target.parent.mkdir(parents=True,exist_ok=True)
    if source.resolve()==target.resolve():
        return size,sha256(source),False
    for attempt in range(3):
        try:
            if target.is_file() and target.stat().st_size==size:
                digest=sha256(source)
                if sha256(target)==digest:
                    return size,digest,False
            tmp=target.with_name(target.name+'.part')
            h=hashlib.sha256()
            with source.open('rb') as fi,tmp.open('wb') as fo:
                for chunk in iter(lambda:fi.read(1024*1024),b''):
                    fo.write(chunk);h.update(chunk)
            digest=h.hexdigest()
            if tmp.stat().st_size!=size or sha256(tmp)!=digest:
                raise IOError(f'Copy verification failed: {target}')
            tmp.replace(target)
            return size,digest,True
        except OSError:
            if attempt==2: raise
            time.sleep(1+attempt)


def export_best(runs, output):
    import numpy as np
    from export_official_scores import discover_groups
    groups=discover_groups(runs)
    slug, group=max(groups.items(),key=lambda item:np.mean([g['validation'] for g in item[1]]))
    rep=sorted(group,key=lambda g:(g['validation'],g['seed']))[len(group)//2]
    path=Path(rep['path']); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    _,digest,_=copy_verified(path/'weights.pt',output/'best.pt')
    meta=dict(config_id=path.parent.name.rsplit('__',1)[-1],configuration=slug,selection_metric='mean_validation_score',validation_mean=float(np.mean([g['validation'] for g in group])),selection_of_seed='median_validation_score',seed=int(rep['seed']),seed_validation_score=float(rep['validation']),seed_official_score=float(rep['official']),official_mean=float(np.mean([g['official'] for g in group])),source_weights=(Path('runs')/path.parent.name/path.name/'weights.pt').as_posix(),weights_sha256=digest,training_args={k:v for k,v in rep['cfg'].items() if k not in ('save_path','log_dir')})
    json_write(output/'best_config.json',meta)
    return meta


def check_weights(path):
    if not zipfile.is_zipfile(path):
        raise ValueError(f'Invalid PyTorch ZIP checkpoint: {path}')
    import torch
    from network import QNetwork
    state=torch.load(path,map_location='cpu',weights_only=True)
    QNetwork(4,3).load_state_dict(state,strict=True)
    if not all(torch.isfinite(t).all().item() for t in state.values()):
        raise ValueError(f'Non-finite network weights: {path}')


def build_plan(source_runs, source_cache, project, report, output):
    from export_official_scores import discover_groups
    from visualization.official_scores import read_official_group
    groups=discover_groups(source_runs)
    ids={read_official_group(group)[0] for group in groups.values()}
    if ids!=EXPECTED_IDS:
        raise ValueError(f'Expected 14 exact configurations; missing {sorted(EXPECTED_IDS-ids)}, unexpected {sorted(ids-EXPECTED_IDS)}')
    tasks={}; missing=[]
    def add(src,rel):
        src=Path(src); dst=output/rel
        if not src.is_file() or src.stat().st_size==0:
            missing.append(str(src));return
        if dst in tasks and tasks[dst]!=src:raise ValueError(f'Duplicate destination: {dst}')
        tasks[dst]=src
    for group in groups.values():
        for run in group:
            p=Path(run['path']); rel=p.relative_to(source_runs)
            for name in RUN_FILES: add(p/name,Path('runs')/rel/name)
            pk=p/'diag_final_100.pkl'
            if not pk.is_file(): pk=source_cache/rel/'diag_final_100.pkl'
            add(pk,Path('_diagnostics_cache')/rel/'diag_final_100.pkl')
            if pk.with_suffix('.json').is_file():
                add(pk.with_suffix('.json'),Path('_diagnostics_cache')/rel/'diag_final_100.json')
    tuning=source_runs/'tuning'; count=0
    for done in sorted(tuning.glob('**/seed_*/done.json')):
        p=done.parent; count+=1
        for name in TUNE_FILES: add(p/name,Path('runs')/p.relative_to(source_runs)/name)
    if not count:missing.append(str(tuning/'**/seed_*/done.json'))
    add(source_runs/'optuna.db',Path('runs/optuna.db'))
    code_files = [f for f in project.iterdir() if f.is_file() and (f.suffix in ('.py', '.ipynb', '.md') or f.name in ('requirements.txt', '.gitignore'))]
    code_files += [f for f in (project/'visualization').rglob('*.py') if '__pycache__' not in f.parts]
    for f in sorted(code_files):
        add(f,f.relative_to(project))
    for stage in STAGES:
        folder=report/stage
        if not (folder/'official_scores_by_episode.csv').is_file():missing.append(str(folder/'official_scores_by_episode.csv'))
        for f in sorted(folder.glob('*')):
            if f.is_file() and f.suffix.lower() in ('.csv','.png'): add(f,Path('results')/stage/f.name)
    if len(list(report.glob('*/*.png')))!=72:
        raise ValueError('The figure snapshot must contain exactly 72 PNGs.')
    add(report/'diagnostics_all_14.csv',Path('results/diagnostics_all_14.csv'))
    if missing:
        raise FileNotFoundError(f'{len(missing)} required files missing:\n'+'\n'.join(missing[:40]))
    return tasks,count


def assemble(source_runs, source_cache, project, report, output, workers=6):
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    from export_diagnostics import export_diagnostics
    from validate_report import validate
    source_runs,source_cache,project,report,output=(Path(p).expanduser().resolve() for p in (source_runs,source_cache,project,report,output))
    if source_runs==output or output in source_runs.parents or source_runs in output.parents:
        raise ValueError('The source and final folder must be distinct.')
    print('Checking source files and official scores...',flush=True)
    tasks,tuning_count=build_plan(source_runs,source_cache,project,report,output)
    print(f'{len(tasks)} files planned, 98 final networks, {tuning_count} tuning runs.',flush=True)
    output.mkdir(parents=True,exist_ok=True)
    marker=output/'release_validation.json'
    json_write(marker,dict(status='IN_PROGRESS',scope='copy and verification of existing results'))
    manifest=[]; copied=0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(copy_verified,src,dst):dst for dst,src in tasks.items()}
            for i,future in enumerate(as_completed(futures),1):
                dst=futures[future];size,digest,changed=future.result();copied+=changed
                manifest.append(dict(path=dst.relative_to(output).as_posix(),bytes=size,sha256=digest))
                if i%100==0 or i==len(tasks):print(f'{i}/{len(tasks)} verified ({copied} copied)',flush=True)
        pd.DataFrame(manifest).sort_values('path').to_csv(output/'copy_manifest.csv',index=False)
        print('Validating 9,800 official scores and all PNGs...',flush=True)
        status=validate(output/'runs',output/'results')
        print('Exporting detailed diagnostic CSVs from the 98 PKL caches...',flush=True)
        previous=pd.read_csv(report/'diagnostics_all_14.csv').sort_values('config').reset_index(drop=True)
        actual=export_diagnostics(output/'runs',output/'_diagnostics_cache',output/'results').reset_index(drop=True)
        if previous.config.tolist()!=actual.config.tolist():raise ValueError('Diagnostic configuration mismatch')
        np.testing.assert_array_equal(actual[['episodes','observations']],previous[['episodes','observations']])
        np.testing.assert_allclose(actual[['bias','mae','corr']],previous[['bias','mae','corr']],rtol=0,atol=1e-8)
        best=export_best(output/'runs',output/'weights')
        weights=list((output/'runs').glob('*__*/seed_*/weights.pt'))
        caches=list((output/'_diagnostics_cache').glob('*__*/seed_*/diag_final_100.pkl'))
        if len(weights)!=98 or len(caches)!=98:raise ValueError(f'Expected 98 weights and caches, found {len(weights)} and {len(caches)}')
        for p in weights:check_weights(p)
        check_weights(output/'weights'/'best.pt')
        old=[output/s for s in STAGES if (output/s).exists()]
        if old:
            backup=output.parent/f'{output.name}_ancienne_version_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
            backup.mkdir()
            for p in old: shutil.move(str(p),str(backup/p.name))
            for name in ('diagnostics_all_14.csv','export_validation.json','validation_report_previous_13.json'):
                if (output/name).is_file():shutil.move(str(output/name),str(backup/name))
            print('Previous partial report preserved:',backup,flush=True)
        final=dict(status='PASS',scope='source copies SHA-256 verified; official CSVs, PNGs, diagnostic CSVs and PyTorch state dictionaries loaded strictly into QNetwork; no simulator/evaluator or new training run',configurations=14,training_runs=98,tuning_runs=tuning_count,official_scores=9800,diagnostic_caches=98,diagnostic_observations=int(actual.observations.sum()),png_count=status['png_count'],pdf_count=status['pdf_count'],source_files_verified=len(tasks),source_files_copied=copied,best=best,official_evaluator_present=(output/'evaluate.py').is_file())
        json_write(marker,final)
        print(json.dumps(final,ensure_ascii=False,indent=2),flush=True)
        if not final['official_evaluator_present']:print('Reminder: copy the unchanged official evaluate.py into the project before running the experiment notebook.',flush=True)
        return final
    except Exception as e:
        json_write(marker,dict(status='FAILED',error=str(e),scope='partial files retained; rerun safely to resume'))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-runs',required=True);p.add_argument('--source-cache',required=True);p.add_argument('--project',default=str(Path(__file__).parent));p.add_argument('--report',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();assemble(a.source_runs,a.source_cache,a.project,a.report,a.output,a.workers)
