"""Diagnose the separate HPO experiment before any final selection."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_architecture_hpo import (ROOT, CurrentStateCNN, ShallowMLP, DeepMLP, FEATURE_NAMES,
    load_trajectory_file, group_by_engine, make_engine_split, find_constant_features,
    fit_standardizer, eligible_cycle_statistics, build_stage2_arrays, choose_torch_compute)
import torch
from ee541_rul.training import _predict, _load_checkpoint
from ee541_rul.metrics import metric_bundle

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--data-dir',type=Path,required=True)
    a=p.parse_args(); out=a.run_dir/'diagnostic_review'; out.mkdir(exist_ok=True)
    rows=[]; engines=[]
    for path in sorted(a.run_dir.glob('*/metrics.json')):
        f=pd.read_csv(path.parent/'predictions.csv'); m=json.loads(path.read_text())
        for uid,g in f.groupby('unit_id'):
            g=g.sort_values('cycle'); delta=g.predicted_rul.diff().dropna(); error=g.predicted_rul-g.actual_rul
            engines.append(dict(trial=path.parent.name,unit_id=int(uid),failure_cycle=int((g.cycle+g.actual_rul).iloc[0]),
                rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.abs(error).mean()),bias=float(error.mean()),
                negative_count=int((g.predicted_rul<0).sum()), upward_fraction=float((delta>0).mean()),
                largest_upward_step=float(max(0,delta.max())),mean_upward_step=float(delta[delta>0].mean()) if (delta>0).any() else 0))
        er=pd.DataFrame([r for r in engines if r['trial']==path.parent.name])
        rows.append(dict(trial=path.parent.name,**m['overall'],negative_count=int((f.predicted_rul<0).sum()),
            mean_engine_upward_fraction=float(er.upward_fraction.mean()),worst_engine_mae=float(er.mae.max())))
    pd.DataFrame(engines).to_csv(out/'per_engine_diagnostics.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'trial_diagnostics.csv',index=False)
    if not (a.run_dir/'summary.json').exists():
        print('Partial diagnostic review saved; search still incomplete'); return
    summary=json.loads((a.run_dir/'summary.json').read_text())
    records=load_trajectory_file(a.data_dir/'train_FD001.txt'); grouped=group_by_engine(records)
    ti,vi=make_engine_split(grouped,validation_fraction=.2,seed=541)
    retained=tuple(f for f in FEATURE_NAMES if f not in find_constant_features(records,ti))
    stats=fit_standardizer(records,ti,retained); cm,cs=eligible_cycle_statistics(grouped,ti,30)
    val=build_stage2_arrays(grouped,vi,30,retained,stats,cm,cs)
    device=torch.device(choose_torch_compute().device); occlusions=[]
    for family,winner in summary['winners'].items():
        folder=a.run_dir/winner['name']; c=json.loads((folder/'config.json').read_text())
        key='summary' if family=='mlp' else 'window'
        if family=='mlp':
            model=ShallowMLP(val[key].shape[1],c['width']) if c['depth']==1 else DeepMLP(val[key].shape[1],c['width'],c['depth'])
        else: model=CurrentStateCNN(val[key].shape[1],c['width'],c['depth'])
        checkpoint=_load_checkpoint(folder/'best.pt',device); model.load_state_dict(checkpoint['model_state']); model.to(device)
        def predict(x):
            return _predict(model,x,c['batch_size'],device,device.type=='cuda')*checkpoint['target_deviation']+checkpoint['target_mean']
        original=predict(val[key]); saved=pd.read_csv(folder/'predictions.csv')
        assert np.allclose(original,saved.predicted_rul,rtol=1e-4,atol=.02), 'Checkpoint reproduction failed'
        baseline=metric_bundle(val['target'],original)['rmse']
        for i,feature in enumerate(retained):
            x=val[key].copy()
            if family=='mlp': x[:,[1+i,1+len(retained)+i,1+2*len(retained)+i]]=0
            else: x[:,1+i,:]=0
            score=metric_bundle(val['target'],predict(x))['rmse']
            occlusions.append(dict(family=family,feature=feature,rmse_increase=score-baseline))
    occ=pd.DataFrame(occlusions); occ.to_csv(out/'finalist_sensor_dependence.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,7),constrained_layout=True)
    for ax,family in zip(axes,['mlp','cnn']):
        d=occ[occ.family==family].sort_values('rmse_increase'); ax.barh(d.feature,d.rmse_increase)
        ax.set(title=family+' sensor dependence',xlabel='RMSE increase after zeroing channel (cycles)')
    fig.savefig(out/'sensor_dependence.png',dpi=150); plt.close(fig)
    e=pd.DataFrame(engines)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for family,winner in summary['winners'].items():
        d=e[e.trial==winner['name']]
        axes[0].scatter(d.failure_cycle,d.bias,label=family)
        axes[1].scatter(d.failure_cycle,d.mae,label=family)
    axes[0].axhline(0,color='black',lw=1)
    axes[0].set(xlabel='Validation engine failure cycle',ylabel='Mean signed error (cycles)',title='Long-life underprediction diagnostic')
    axes[1].set(xlabel='Validation engine failure cycle',ylabel='MAE (cycles)',title='Error by engine lifetime')
    for ax in axes: ax.legend()
    fig.savefig(out/'lifetime_error.png',dpi=150); plt.close(fig)
    # Paired bootstrap samples whole engines, preserving within-engine dependence.
    rng=np.random.default_rng(2541)
    candidate_frames={f:pd.read_csv(a.run_dir/w['name']/'predictions.csv') for f,w in summary['winners'].items()}
    left=candidate_frames['mlp']; right=candidate_frames['cnn']
    joined=left.merge(right,on=['unit_id','cycle'],suffixes=('_mlp','_cnn'),validate='one_to_one')
    assert np.allclose(joined.actual_rul_mlp,joined.actual_rul_cnn)
    joined['se_mlp']=(joined.predicted_rul_mlp-joined.actual_rul_mlp)**2
    joined['se_cnn']=(joined.predicted_rul_cnn-joined.actual_rul_cnn)**2
    totals=joined.groupby('unit_id').agg(se_mlp=('se_mlp','sum'),se_cnn=('se_cnn','sum'),n=('cycle','size'))
    ix=rng.integers(0,len(totals),size=(2000,len(totals)))
    n=totals.n.to_numpy()[ix].sum(axis=1)
    difference=np.sqrt(totals.se_cnn.to_numpy()[ix].sum(axis=1)/n)-np.sqrt(totals.se_mlp.to_numpy()[ix].sum(axis=1)/n)
    uncertainty={'comparison':'CNN minus MLP RMSE; seed 541 selected configurations',
        'engine_bootstrap_percentile_95_interval':np.quantile(difference,[.025,.975]).tolist(),
        'replicates':2000,'seed':2541,
        'limitation':'Descriptive uncertainty conditional on this reused validation set and selected candidates; does not correct selection bias.'}
    (out/'engine_uncertainty.json').write_text(json.dumps(uncertainty,indent=2),encoding='utf-8')
    decisions=['# Diagnostic review before final selection','', 'This is post-test exploratory validation evidence. Negative values and upward steps are preserved. Sensor occlusion measures model dependence, not causality.','']
    for family,seed in summary['seed_summary'].items():
        decisions.append(f"- {family}: mean RMSE {seed['rmse_mean']:.4f}, SD {seed['rmse_sd']:.4f}; incumbent guardrails per seed: {seed.get('passes_incumbent_guardrails_each_seed')}. Candidate remains provisional pending review of trajectories and life-stage behavior.")
    decisions += ['', 'No official test evaluation was performed by this experiment. No output clipping, target cap, or feature deletion was introduced during search.']
    (out/'review.md').write_text('\n'.join(decisions),encoding='utf-8')
    print('DIAGNOSTICS COMPLETE',out)
if __name__=='__main__': main()
