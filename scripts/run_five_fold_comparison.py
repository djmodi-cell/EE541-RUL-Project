"""Separate five-fold robustness comparison of three frozen RUL recipes."""
from __future__ import annotations
import argparse, hashlib, json, random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_architecture_hpo import (ROOT, CurrentStateCNN, ShallowMLP, DeepMLP, write,
    load_trajectory_file, group_by_engine, validate_trajectories, FEATURE_NAMES,
    find_constant_features, fit_standardizer, eligible_cycle_statistics,
    build_stage2_arrays, choose_torch_compute, execution_provenance,
    set_reproducible_seed, fit_regressor, metric_bundle, metrics_by_rul_band, draw_model)
from ee541_rul.stage3 import build_adaptive_summary_arrays
import matplotlib.pyplot as plt

RECIPES = {
    'original_mlp_w50': dict(learning_rate=.001,weight_decay=0.,batch_size=64,width=32,depth=1,maximum_epochs=60,early_stopping_patience=10,minimum_validation_loss_change=.0001),
    'tuned_mlp_w30': dict(learning_rate=.0001,weight_decay=0.,batch_size=32,width=16,depth=2,maximum_epochs=100,early_stopping_patience=15,minimum_validation_loss_change=0.),
    'tuned_cnn_w30': dict(learning_rate=.001,weight_decay=.0001,batch_size=64,width=32,depth=1,maximum_epochs=100,early_stopping_patience=15,minimum_validation_loss_change=0.)}

def per_engine(frame):
    result=[]
    for uid,g in frame.groupby('unit_id'):
        g=g.sort_values('cycle'); e=g.predicted_rul-g.actual_rul; d=g.predicted_rul.diff().dropna()
        result.append(dict(unit_id=int(uid),mse=float((e**2).mean()),mae=float(e.abs().mean()),bias=float(e.mean()),
            failure_cycle=int((g.cycle+g.actual_rul).iloc[0]),negative_count=int((g.predicted_rul<0).sum()),
            upward_fraction=float((d>0).mean()) if len(d) else 0.,maximum_upward_step=float(max(0,d.max())) if len(d) else 0.))
    return pd.DataFrame(result)

def metrics(frame,cuts):
    e=per_engine(frame)
    selected=frame.merge(cuts,on=['unit_id','cycle'],validate='one_to_one')
    assert len(selected)==3*frame.unit_id.nunique()
    t=per_engine(selected)
    return dict(overall=metric_bundle(frame.actual_rul,frame.predicted_rul),bands=metrics_by_rul_band(frame.actual_rul,frame.predicted_rul),
        engine_balanced_rmse=float(np.sqrt(e.mse.mean())),engine_balanced_mae=float(e.mae.mean()),
        truncated_engine_balanced_rmse=float(np.sqrt(t.mse.mean())),negative_count=int(e.negative_count.sum()),
        mean_engine_upward_fraction=float(e.upward_fraction.mean()))

def trajectories(frame,path,title):
    ids=sorted(frame.unit_id.unique()); fig,axes=plt.subplots(5,4,figsize=(18,18),constrained_layout=True)
    for ax,uid in zip(axes.flat,ids):
        g=frame[frame.unit_id==uid].sort_values('cycle')
        ax.plot(g.cycle,g.actual_rul,color='black',label='True')
        ax.plot(g.cycle,g.predicted_rul,label='Predicted')
        ax.set(title=f'Engine {uid}',xlabel='Observed cycle',ylabel='RUL cycles');ax.legend(fontsize=7)
    fig.suptitle(title);fig.savefig(path,dpi=140);plt.close(fig)

def aggregate(out,fold_results,cuts):
    pooled={}; scores={}
    for name in RECIPES:
        f=pd.concat([pd.read_csv(out/f'fold_{i}'/name/'predictions.csv').assign(fold=i) for i in range(5)],ignore_index=True)
        assert f.unit_id.nunique()==100 and not f.duplicated(['unit_id','cycle']).any()
        f.to_csv(out/f'{name}_out_of_fold_predictions.csv',index=False)
        per_engine(f).to_csv(out/f'{name}_engine_diagnostics.csv',index=False)
        pooled[name]=f;scores[name]=metrics(f,cuts)
    base=scores['original_mlp_w50']; base_e=per_engine(pooled['original_mlp_w50']).set_index('unit_id')
    decisions={}
    for name in ['tuned_mlp_w30','tuned_cnn_w30']:
        candidate=scores[name]; e=per_engine(pooled[name]).set_index('unit_id').loc[base_e.index]
        ix=np.random.default_rng(3541).integers(0,100,(2000,100))
        differences=np.sqrt(e.mse.to_numpy()[ix].mean(axis=1))-np.sqrt(base_e.mse.to_numpy()[ix].mean(axis=1))
        ci=np.quantile(differences,[.025,.975]).tolist()
        fold_wins=sum(fold_results[i][name]['engine_balanced_rmse']<fold_results[i]['original_mlp_w50']['engine_balanced_rmse'] for i in range(5))
        checks=dict(rmse_gain_at_least_2_percent=candidate['engine_balanced_rmse']<=base['engine_balanced_rmse']*.98,
            mae_within_1_percent=candidate['engine_balanced_mae']<=base['engine_balanced_mae']*1.01,
            near_failure_bias_within_2_cycles=abs(candidate['bands']['near_failure_0_30']['signed_bias'])<=abs(base['bands']['near_failure_0_30']['signed_bias'])+2,
            wins_at_least_four_folds=fold_wins>=4,paired_engine_interval_below_zero=ci[1]<0)
        decisions[name]=dict(checks=checks,passes_numeric_gate=all(checks.values()),fold_wins=fold_wins,
            rmse_improvement_percent=100*(base['engine_balanced_rmse']-candidate['engine_balanced_rmse'])/base['engine_balanced_rmse'],
            paired_engine_bootstrap_95_interval=ci)
    table=pd.DataFrame([dict(fold=i,model=n,**{k:r[k] for k in ['engine_balanced_rmse','engine_balanced_mae','truncated_engine_balanced_rmse','negative_count','mean_engine_upward_fraction']}) for i,rs in fold_results.items() for n,r in rs.items()])
    table.to_csv(out/'fold_metrics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
    for name in RECIPES:
        g=table[table.model==name];axes[0].plot(g.fold+1,g.engine_balanced_rmse,marker='o',label=name)
    axes[0].set(xlabel='Held-out fold',ylabel='Engine-balanced RMSE',title='Does the ranking persist?');axes[0].legend(fontsize=8)
    axes[1].bar(list(scores),[s['engine_balanced_rmse'] for s in scores.values()]);axes[1].tick_params(axis='x',rotation=15)
    axes[1].set(ylabel='Engine-balanced RMSE',title='All 100 held-out engines')
    fig.savefig(out/'five_fold_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for name,f in pooled.items():
        e=per_engine(f);axes[0].scatter(e.failure_cycle,e.bias,s=12,alpha=.6,label=name)
        axes[1].scatter(e.failure_cycle,np.sqrt(e.mse),s=12,alpha=.6,label=name)
    axes[0].axhline(0,color='black',lw=1);axes[0].set(xlabel='Engine lifetime',ylabel='Signed bias',title='Lifetime-dependent bias')
    axes[1].set(xlabel='Engine lifetime',ylabel='Engine RMSE',title='Lifetime-dependent error')
    for ax in axes:ax.legend(fontsize=7)
    fig.savefig(out/'lifetime_diagnostics.png',dpi=150);plt.close(fig)
    summary=dict(status='complete',experiment='validation_robustness_v2',scores=scores,decisions=decisions,
        interpretation='Development robustness comparison. Fold labels also select early-stopping epochs. Candidate selection reused development data; not nested CV or an independent generalization estimate.',
        official_test_evaluated=False,completed_fits=15)
    write(out/'summary.json',summary)
    lines=['# Five-fold execution decision','',summary['interpretation'],'']
    for name,s in scores.items():lines.append(f"- {name}: engine-balanced RMSE {s['engine_balanced_rmse']:.4f}; MAE {s['engine_balanced_mae']:.4f}; negatives {s['negative_count']}; upward fraction {s['mean_engine_upward_fraction']:.4f}.")
    for name,d in decisions.items():lines.append(f"- {name}: gate passes={d['passes_numeric_gate']}; fold wins={d['fold_wins']}/5; checks={d['checks']}. Review trajectories before accepting.")
    (out/'decision_review.md').write_text('\n'.join(lines),encoding='utf-8')
    print('COMPLETE',json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=ROOT/'configs/validation_robustness_v2.json');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(a.manifest.read_text()); records=load_trajectory_file(a.data_dir/'train_FD001.txt');grouped=group_by_engine(records)
    assert validate_trajectories(grouped)['passed']
    assert sorted(u for f in manifest['folds'] for u in f['validation_ids'])==sorted(grouped)
    for f in manifest['folds']:
        assert len(f['validation_ids'])==20 and len(f['training_ids'])==80
        assert set(f['training_ids']).isdisjoint(f['validation_ids']) and set(f['training_ids'])|set(f['validation_ids'])==set(grouped)
    rng=random.Random(1541);cuts=pd.DataFrame([dict(unit_id=uid,cycle=t) for uid in sorted(grouped) for t in sorted(rng.sample(list(range(30,len(grouped[uid])+1)),3))])
    compute=choose_torch_compute();device=torch.device(compute.device);print(compute.reason,flush=True)
    declaration=dict(experiment='validation_robustness_v2',manifest=manifest,recipes=RECIPES,compute=compute.to_dict(),
        provenance=execution_provenance(ROOT),smoke=a.smoke,data_sha256=hashlib.sha256((a.data_dir/'train_FD001.txt').read_bytes()).hexdigest(),
        selection='engine-balanced RMSE with predefined guardrails',checkpoint_rule='original recipe uses its original stopping settings; challengers use HPO stopping settings; validation-window MSE selects epochs')
    if (out/'declaration.json').exists():
        prior=json.loads((out/'declaration.json').read_text())
        for key in ['manifest','recipes','smoke','data_sha256']:assert prior[key]==declaration[key]
        assert prior['provenance']['git']['commit']==declaration['provenance']['git']['commit']
    else:write(out/'declaration.json',declaration)
    cuts.to_csv(out/'predeclared_truncation_endpoints.csv',index=False)
    fold_results={}
    for fold in manifest['folds'][:1 if a.smoke else 5]:
        i=fold['fold'];directory=out/f'fold_{i}';directory.mkdir(exist_ok=True)
        ti,vi=fold['training_ids'],fold['validation_ids']
        constant=find_constant_features(records,ti);retained=tuple(f for f in FEATURE_NAMES if f not in constant)
        stats=fit_standardizer(records,ti,retained);cm,cs=eligible_cycle_statistics(grouped,ti,30)
        write(directory/'preprocessing.json',dict(standardizer=asdict(stats),retained_features=retained,constant_features=constant,cycle_mean=cm,cycle_std=cs,validation_ids=vi))
        tr=build_stage2_arrays(grouped,ti,30,retained,stats,cm,cs);va=build_stage2_arrays(grouped,vi,30,retained,stats,cm,cs)
        tr50=build_adaptive_summary_arrays(grouped,ti,50,30,retained,stats,cm,cs);va50=build_adaptive_summary_arrays(grouped,vi,50,30,retained,stats,cm,cs)
        for left,right in [(tr,tr50),(va,va50)]:
            for key in ['unit_id','cycle','target']:assert np.array_equal(left[key],right[key])
        fold_results[i]={};frames={}
        for name,recipe in RECIPES.items():
            folder=directory/name;folder.mkdir(exist_ok=True)
            if (folder/'metrics.json').exists():
                fold_results[i][name]=json.loads((folder/'metrics.json').read_text());frames[name]=pd.read_csv(folder/'predictions.csv');continue
            config=dict(recipe,split_seed=2541,training_seed=541)
            if a.smoke:config['maximum_epochs']=2
            write(folder/'config.json',config);set_reproducible_seed(541)
            if name=='original_mlp_w50':
                x,y=tr50['summary'],va50['summary'];model=ShallowMLP(x.shape[1],32)
            elif name=='tuned_mlp_w30':
                x,y=tr['summary'],va['summary'];model=DeepMLP(x.shape[1],16,2)
            else:
                x,y=tr['window'],va['window'];model=CurrentStateCNN(x.shape[1],32,1)
            assert model(torch.from_numpy(x[:3])).shape==(3,) and np.isfinite(x).all() and np.isfinite(y).all()
            print('START',i,name,flush=True)
            pred,trace=fit_regressor(model,x,tr['target'],y,va['target'],device,folder,config)
            assert np.isfinite(pred).all()
            frame=pd.DataFrame(dict(unit_id=va['unit_id'],cycle=va['cycle'],actual_rul=va['target'],predicted_rul=pred))
            frame.to_csv(folder/'predictions.csv',index=False);per_engine(frame).to_csv(folder/'engine_diagnostics.csv',index=False)
            result=dict(metrics(frame,cuts),fold=i,model=name,trace=trace,parameters=sum(p.numel() for p in model.parameters()))
            draw_model(folder,folder/'diagnostic.png',f'Fold {i+1}: {name}')
            trajectories(frame,folder/'all_engine_trajectories.png',f'Fold {i+1}: {name}')
            write(folder/'metrics.json',result);fold_results[i][name]=result;frames[name]=frame
            with (out/'execution_log.md').open('a',encoding='utf-8') as log:log.write(f"\n- Fold {i+1}, {name}: engine-balanced RMSE {result['engine_balanced_rmse']:.4f}; best epoch {trace['best_epoch']}; {compute.device}. Recipe unchanged.\n")
            print('DONE',i,name,result['engine_balanced_rmse'],flush=True)
        fig,axes=plt.subplots(5,4,figsize=(18,18),constrained_layout=True)
        for ax,uid in zip(axes.flat,vi):
            base=frames['original_mlp_w50'];base=base[base.unit_id==uid]
            ax.plot(base.cycle,base.actual_rul,color='black',label='True')
            for name,f in frames.items():
                g=f[f.unit_id==uid];ax.plot(g.cycle,g.predicted_rul,label=name,linewidth=.8)
            ax.set(title=f'Engine {uid}',xlabel='Observed cycle',ylabel='RUL cycles');ax.legend(fontsize=6)
        fig.savefig(directory/'matched_engine_comparison.png',dpi=140);plt.close(fig)
    if a.smoke:
        write(out/'smoke_complete.json',dict(status='passed',fits=3,compute=compute.to_dict()));print('SMOKE PASSED',flush=True)
    else:aggregate(out,fold_results,cuts)
if __name__=='__main__':main()
