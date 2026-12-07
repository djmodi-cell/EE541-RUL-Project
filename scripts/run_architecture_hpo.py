"""Separate, reproducible architecture/HPO experiment; validation only."""
from __future__ import annotations
import argparse, itertools, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ee541_rul.data import FEATURE_NAMES, load_trajectory_file, group_by_engine, validate_trajectories, make_engine_split, find_constant_features, fit_standardizer
from ee541_rul.stage2_data import build_stage2_arrays, eligible_cycle_statistics
from ee541_rul.models import ShallowMLP, DeepMLP
from ee541_rul.training import fit_regressor, set_reproducible_seed
from ee541_rul.runtime import choose_torch_compute, execution_provenance
from ee541_rul.metrics import metric_bundle, metrics_by_rul_band
from generate_report_figures import draw_model

class CurrentStateCNN(nn.Module):
    def __init__(self, channels, width, depth, current=True):
        super().__init__()
        self.current = current
        layers = []
        # Channel zero is endpoint age. Convolve sensors only.
        previous = channels - 1
        for _ in range(depth):
            layers += [nn.Conv1d(previous, width, 5, padding=2), nn.ReLU()]
            previous = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(width + (channels if current else 0), 1)
    def forward(self, x):
        pooled = self.features(x[:, 1:, :]).mean(dim=-1)
        if self.current:
            pooled = torch.cat([pooled, x[:, :, -1]], dim=1)
        return self.head(pooled).squeeze(-1)

def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def proposals():
    keys = ['learning_rate','weight_decay','batch_size','width','depth']
    reference = (0.001, 0., 64, 32, 1)
    pool = list(itertools.product([.0001,.0003,.001,.003],[0.,.0001,.001],[32,64],[16,32,64],[1,2]))
    pool.remove(reference)
    chosen = [reference] + random.Random(541).sample(pool, 11)
    return [dict(zip(keys, row)) for row in chosen]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--incumbent', type=Path)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    compute = choose_torch_compute()
    device = torch.device(compute.device)
    print(compute.reason, flush=True)
    records = load_trajectory_file(args.data_dir / 'train_FD001.txt')
    grouped = group_by_engine(records)
    assert validate_trajectories(grouped)['passed']
    train_ids, val_ids = make_engine_split(grouped, validation_fraction=.2, seed=541)
    retained = tuple(f for f in FEATURE_NAMES if f not in find_constant_features(records, train_ids))
    stats = fit_standardizer(records, train_ids, retained)
    cm, cs = eligible_cycle_statistics(grouped, train_ids, 30)
    train = build_stage2_arrays(grouped, train_ids, 30, retained, stats, cm, cs)
    val = build_stage2_arrays(grouped, val_ids, 30, retained, stats, cm, cs)
    assert set(train_ids).isdisjoint(val_ids)
    for data in [train, val]:
        assert len(data['summary']) == len(data['window']) == len(data['target'])
        assert np.isfinite(data['window']).all()
    rng = random.Random(1541)
    truncation = [rng.choice(np.flatnonzero(val['unit_id'] == uid).tolist()) for uid in sorted(val_ids)]
    config_list = proposals()
    declaration = {'experiment':'architecture_hpo_v1', 'status':'post-test exploratory validation-only', 'proposals':config_list,
        'training_ids':list(map(int,train_ids)), 'validation_ids':list(map(int,val_ids)), 'retained_features':retained,
        'window':30, 'compute':compute.to_dict(), 'provenance':execution_provenance(ROOT),
        'smoke':args.smoke, 'truncation_indices':truncation,
        'train_rows':len(train['target']), 'validation_rows':len(val['target'])}
    declaration_path = out / 'declaration.json'
    if declaration_path.exists():
        prior = json.loads(declaration_path.read_text())
        assert prior['proposals'] == config_list and prior['smoke'] == args.smoke
        assert prior['provenance']['git']['commit'] == declaration['provenance']['git']['commit'], 'Use a new directory for changed code'
    else:
        write(declaration_path, declaration)
    pd.DataFrame({'unit_id':val['unit_id'], 'cycle':val['cycle'], 'actual_rul':val['target']}).to_csv(out/'validation_endpoints.csv',index=False)
    pd.DataFrame({'unit_id':val['unit_id'][truncation], 'cycle':val['cycle'][truncation]}).to_csv(out/'truncation_endpoints.csv',index=False)
    results = []
    def run(family, index, seed, current=True):
        name = f'{family}_config{index:02d}_seed{seed}' + ('' if current else '_without_current')
        folder = out/name
        folder.mkdir(exist_ok=True)
        done = folder/'metrics.json'
        if done.exists():
            result = json.loads(done.read_text())
            results.append(result)
            return result
        proposal = config_list[index]
        config = dict(proposal, split_seed=541, training_seed=seed, maximum_epochs=2 if args.smoke else 100,
            early_stopping_patience=15, minimum_validation_loss_change=0.)
        write(folder/'config.json', dict(config, family=family, current_state_head=current, device=compute.to_dict()))
        set_reproducible_seed(seed)
        if family == 'mlp':
            key='summary'
            model = ShallowMLP(train[key].shape[1],config['width']) if config['depth']==1 else DeepMLP(train[key].shape[1],config['width'],config['depth'])
        else:
            key='window'
            model = CurrentStateCNN(train[key].shape[1],config['width'],config['depth'],current)
        assert model(torch.from_numpy(train[key][:3])).shape == (3,)
        print('START',name, config, flush=True)
        # Interrupted trials restart from their declared seed, not partially restored RNG state.
        prediction, trace = fit_regressor(model,train[key],train['target'],val[key],val['target'],device,folder,config)
        assert np.isfinite(prediction).all()
        frame = pd.DataFrame({'unit_id':val['unit_id'],'cycle':val['cycle'],'actual_rul':val['target'],'predicted_rul':prediction})
        frame.to_csv(folder/'predictions.csv',index=False)
        error = prediction-val['target']
        per_engine = pd.DataFrame({'unit_id':val['unit_id'],'squared_error':error**2}).groupby('unit_id').squared_error.mean()
        result = {'name':name,'family':family,'config_index':index,'seed':seed,'current_state_head':current,
            'overall':metric_bundle(val['target'],prediction),'bands':metrics_by_rul_band(val['target'],prediction),
            'truncation':metric_bundle(val['target'][truncation],prediction[truncation]),
            'engine_balanced_rmse':float(np.sqrt(per_engine.mean())), 'trace':trace,
            'parameters':sum(p.numel() for p in model.parameters()), 'negative_predictions':int((prediction<0).sum())}
        draw_model(folder,folder/'diagnostic.png',name)
        # All 20 engines, not just selected examples.
        import matplotlib.pyplot as plt
        fig, axes=plt.subplots(5,4,figsize=(18,18),constrained_layout=True)
        for ax,(uid,rows) in zip(axes.flat,frame.groupby('unit_id')):
            ax.plot(rows.cycle,rows.actual_rul,label='True',color='black')
            ax.plot(rows.cycle,rows.predicted_rul,label='Predicted')
            ax.set(title=f'Engine {uid}',xlabel='Observed cycle',ylabel='RUL cycles'); ax.legend(fontsize=7)
        fig.savefig(folder/'all_engine_trajectories.png',dpi=140); plt.close(fig)
        write(done,result)
        with (out/'execution_log.md').open('a',encoding='utf-8') as log:
            log.write(f"\n- Completed {name}: RMSE {result['overall']['rmse']:.4f}; MAE {result['overall']['mae']:.4f}; best epoch {trace['best_epoch']}; device {compute.device}.\n")
        results.append(result)
        print('DONE',name,json.dumps(result['overall']),flush=True)
        return result
    for index in range(1 if args.smoke else 12):
        for family in ['mlp','cnn']:
            run(family,index,541)
    winners={family:min((r for r in results if r['family']==family),key=lambda r:r['overall']['rmse']) for family in ['mlp','cnn']}
    write(out/'search_winners.json',winners)
    if not args.smoke:
        for family in ['mlp','cnn']:
            for seed in [542,543]:
                run(family,winners[family]['config_index'],seed)
    finalists={family:[r for r in results if r['family']==family and r['config_index']==winners[family]['config_index']] for family in winners}
    summary={'status':'complete','compute':compute.to_dict(),'winners':winners,'seed_summary':{f:{'rmse_mean':float(np.mean([r['overall']['rmse'] for r in rs])), 'rmse_sd':float(np.std([r['overall']['rmse'] for r in rs],ddof=1)) if len(rs)>1 else 0.} for f,rs in finalists.items()}}
    cnn=summary['seed_summary']['cnn']['rmse_mean']; mlp=summary['seed_summary']['mlp']['rmse_mean']
    competitive=cnn <= mlp*1.01
    summary['cnn_ablation_gate']='CNN mean RMSE within 1% of tuned MLP or better'
    summary['cnn_competitive']=competitive
    if competitive and not args.smoke:
        run('cnn',winners['cnn']['config_index'],541,current=False)
    if args.incumbent:
        old=pd.read_csv(args.incumbent)
        aligned=old.merge(pd.DataFrame({'unit_id':val['unit_id'],'cycle':val['cycle'],'truth':val['target']}),on=['unit_id','cycle'],validate='one_to_one')
        assert len(aligned)==len(val['target']) and np.allclose(aligned.actual_rul,aligned.truth)
        summary['incumbent']=metric_bundle(aligned.truth,aligned.predicted_rul)
        summary['incumbent_bands']=metrics_by_rul_band(aligned.truth,aligned.predicted_rul)
        for family,rs in finalists.items():
            base=summary['incumbent']; bias=abs(summary['incumbent_bands']['near_failure_0_30']['signed_bias'])
            summary['seed_summary'][family]['passes_incumbent_guardrails_each_seed']=[r['overall']['rmse']<=base['rmse']*.98 and r['overall']['mae']<=base['mae']*1.01 and abs(r['bands']['near_failure_0_30']['signed_bias'])<=bias+2 for r in rs]
    pd.DataFrame([dict(name=r['name'],family=r['family'],seed=r['seed'],**r['overall']) for r in results]).to_csv(out/'trial_table.csv',index=False)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    for family in ['mlp','cnn']:
        rr=[r for r in results if r['family']==family and r['seed']==541 and r['current_state_head']]
        ax.plot([r['config_index'] for r in rr],[r['overall']['rmse'] for r in rr],marker='o',label=family)
    ax.set(xlabel='Predeclared configuration',ylabel='Validation RMSE (cycles)',title='Equal-budget architecture search'); ax.legend()
    fig.savefig(out/'search_comparison.png',dpi=150); plt.close(fig)
    write(out/'summary.json',summary)
    print('EXPERIMENT COMPLETE',json.dumps(summary['seed_summary']),flush=True)
if __name__=='__main__':
    main()
