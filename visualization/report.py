import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import analysis as A
from experiment_utils import curves, save, output_path, TOTAL, export_scores

def diagnostics_table(groups, name):
    rows = []
    for label, group in groups.items():
        ds = [A.final_diag(g) for g in group]
        q = np.concatenate([d['arrays']['Qsa'] for d in ds])
        g = np.concatenate([d['arrays']['G'] for d in ds])
        err = q-g
        rows.append(dict(config=label, episodes=100*len(ds), observations=len(q), bias=err.mean(), mae=np.abs(err).mean(), corr=np.corrcoef(q,g)[0,1], official=A.official_array(group).mean()))
    df = pd.DataFrame(rows)
    df.to_csv(output_path(name, 'csv'), index=False)
    return df

def compare(groups, name, plot_labels=None, export=True):
    if export:
        export_scores(groups, name, plot_labels)
    for col, title, ylabel in [('bias','Biais Q − G','Q − G'),('mae','Erreur absolue moyenne','|Q − G|'),('corr','Corrélation Q et G','corr(Q,G)')]:
        fig, ax = plt.subplots(figsize=(6,4))
        curves(ax, groups, col, title=title, ylabel=ylabel)
        if col=='bias': ax.axhline(0,color='k',lw=.8)
        save(fig,name+'/'+{'bias':'bias','mae':'mae','corr':'correlation'}[col])
    fig, ax = plt.subplots(figsize=(6,4))
    A.plot_paired(ax,{k:A.by_seed(v) for k,v in groups.items()})
    save(fig,name+'/paired_scores')
    return diagnostics_table(groups,name+'/diagnostics')

def speed(groups, baseline, name):
    fig, ax = plt.subplots(figsize=(6,4))
    xs=np.arange(0,TOTAL+1,10000)
    for label, group in groups.items():
        for threshold, ls in zip([.5*A.official_array(baseline).mean(),.75*A.official_array(baseline).mean()],['-','--']):
            st=np.array([A.steps_to(g,threshold) for g in group])
            ax.plot(xs,[(st<=x).mean() for x in xs],ls=ls,label=f'{label}, seuil {threshold:.1f}')
    ax.set(xlabel="pas d'environnement",ylabel='fraction des seeds ayant atteint le seuil',title="Vitesse d'apprentissage")
    ax.legend(fontsize=8)
    save(fig,name)

def baseline_figures(base, random_score):
    fig, ax=plt.subplots(figsize=(7,4))
    curves(ax,{'baseline':base},'score',title='Évaluation rapide',ylabel='score',seeds=True)
    ax.scatter([TOTAL]*len(base),A.official_array(base),marker='x',c='k',label='évaluation officielle')
    ax.axhline(random_score,ls='--',c='grey',label=f'aléatoire ({random_score:.2f})'); ax.legend(fontsize=8)
    save(fig,'00_baseline/learning_curve')
    export_scores({'baseline':base}, '00_baseline')
    ds=[A.final_diag(g) for g in base]
    fig, ax=plt.subplots(figsize=(6,4))
    curves(ax,{'biais Q − G':base},'bias',title='Calibration de Q',ylabel='Q − G')
    x,M=A.eval_matrix(base,'mae'); A.plot_band(ax,x,M,'|Q − G|'); ax.axhline(0,c='k',lw=.8); ax.legend()
    save(fig,'00_baseline/bias_mae')
    q=np.concatenate([d['arrays']['Qsa'] for d in ds]); g=np.concatenate([d['arrays']['G'] for d in ds])
    fig, ax=plt.subplots(figsize=(6,4)); hb=ax.hexbin(g,q,gridsize=35,bins='log',cmap='viridis'); fig.colorbar(hb,ax=ax,label='Observations')
    lim=[min(g.min(),q.min()),max(g.max(),q.max())]; ax.plot(lim,lim,'r--',label='Q = G'); ax.plot([],[], ' ', label=f'Corrélation : {np.corrcoef(q,g)[0,1]:.3f}'); ax.legend()
    ax.set(xlabel='Retour observé G',ylabel='Q prédit'); save(fig,'00_baseline/q_vs_g')
    delays=np.concatenate([d['arrays']['delays'] for d in ds]); fig,ax=plt.subplots(figsize=(6,4))
    ax.hist(delays,bins=np.arange(.5,max(delays)+1.5),density=True); ax.axvline(np.median(delays),c='r',ls='--',label=f'Médiane : {np.median(delays):.0f}'); ax.legend(); ax.set(xlabel='Pas entre rebond et récompense',ylabel='Densité'); save(fig,'00_baseline/reward_delays')
    x,M=A.binned_matrix(base,'explore_death','episodes'); _,E=A.binned_matrix(base,'epsilon','episodes'); fig,ax=plt.subplots(figsize=(6,4)); A.plot_band(ax,x,M,'observé'); ax.plot(x,1-(1-np.nanmean(E,0))**3,'k--',label='référence théorique'); ax.set(xlabel='Pas d’environnement',ylabel='Fraction des fins d’épisode'); ax.legend(); save(fig,'00_baseline/exploration_deaths')
    return diagnostics_table({'baseline':base},'00_baseline/diagnostics')


def final_figures(groups, name):
    fig, ax = plt.subplots(figsize=(7,4))
    curves(ax, groups, 'score', title='Évaluation rapide', ylabel='score')
    save(fig, name+'/learning_curve')
    fig, ax = plt.subplots(figsize=(7,4))
    scores = [np.concatenate([A._read_json(os.path.join(g['path'], 'official_eval.json'))['scores'] for g in group]) for group in groups.values()]
    ax.boxplot(scores, whis=(0,100), showmeans=True)
    ax.set_xticks(range(1,len(groups)+1), list(groups))
    ax.set_ylabel('Score officiel par épisode')
    save(fig, name+'/official_scores_boxplot_pooled')
    return compare(groups, name, export=False)


def double_mirror_figures(groups, name='08_double_mirror'):
    export_scores(groups, name)
    fig, ax = plt.subplots(figsize=(6,4))
    A.plot_paired(ax, {label:A.by_seed(group) for label,group in groups.items()})
    save(fig,name+'/paired_scores')
    per_seed, aggregate = [], []
    for label, group in groups.items():
        qs, gs = [], []
        for run in group:
            d = A.final_diag(run)
            q = np.asarray(d['arrays']['Qsa']); g = np.asarray(d['arrays']['G'])
            qs.append(q); gs.append(g)
            per_seed.append(dict(configuration=label, seed=run['seed'], score=run['official'],
                                 bias=(q-g).mean(), mae=np.abs(q-g).mean(), corr=np.corrcoef(q,g)[0,1]))
        q = np.concatenate(qs); g = np.concatenate(gs)
        aggregate.append(dict(configuration=label, score=A.official_array(group).mean(),
                              bias=(q-g).mean(), mae=np.abs(q-g).mean(), corr=np.corrcoef(q,g)[0,1],
                              episodes=100*len(group), observations=len(q)))
    df = pd.DataFrame(aggregate)
    pd.DataFrame(per_seed).to_csv(output_path(name+'/per_seed','csv'),index=False)
    df.to_csv(output_path(name+'/comparison','csv'),index=False)
    arrs, _ = A.paired_arrays(*[A.by_seed(g) for g in groups.values()])
    pd.DataFrame([A.compare(*arrs)]).to_csv(output_path(name+'/paired_statistics','csv'),index=False)
    fig, axs = plt.subplots(1,3,figsize=(10,3.8))
    for ax, col, ylabel in zip(axs, ['bias','mae','corr'], ['Biais Q − G','MAE |Q − G|','Corrélation Q, G']):
        ax.bar(np.arange(len(df)), df[col], color=['tab:blue','tab:orange'])
        ax.set_xticks(np.arange(len(df)),list(df.configuration), rotation=15, ha='right')
        ax.set_ylabel(ylabel)
        if col=='bias': ax.axhline(0,color='k',lw=.8)
    save(fig,name+'/calibration')
    return df
