"""Read original Trainer local logs and compare full estimates by rank."""
import argparse
import json
import math
import re
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.model.higher_orders import higher_order_estimate
from scripts.analysis.validate_synthetic import plot_results
from scripts.internal.grid_policy import case_root, fixed_deep_case, validate_policy


def configured_rank_predictions(p, L, r, values):
    """Recompute theory at task rank r, including logs that used effective rank.

    Raw component estimates retain their logged scale convention. Their common
    coefficient and factorial factors cancel in the new/old rescaling below.
    Normalized alignment is evaluated directly from p,L,d,r alone.
    """
    old_rank=values['rank'];old_sigma=values['sigma'];d=values['width']
    sigma=old_sigma*math.sqrt(old_rank/r)
    current=higher_order_estimate(p,L,d,r,sigma)
    previous=higher_order_estimate(p,L,d,old_rank,old_sigma)
    prediction={key:current[key] for key in ('alignment','leading_alignment')}
    for key in ('numerator','gaussian_trace','norm_moment'):
        logged=values.get(f'order_{p}_estimated_{key}')
        if logged is not None:
            prediction[key]=logged*current[key]/previous[key]
    return sigma,prediction


def average_seeds(frame):
    """Plot one point per hyperparameter set, keeping both uncertainty sources."""
    if 'uniform_phi' in frame and frame.uniform_phi.nunique() != 1:
        raise ValueError('Summarize original-spectrum and uniform-Phi experiments separately')
    rows=[]
    for keys,group in frame.groupby(['d','L','r','p','mode']):
        if group.seed.duplicated().any():
            raise ValueError(f'Duplicate old seeds in group {keys}; select one task-seed series')
        row=dict(zip(['d','L','r','p','mode'],keys))
        if 'uniform_phi' in group:
            row['uniform_phi']=bool(group.uniform_phi.iloc[0])
        n=len(group);row['old_seed_count']=n
        for name in ('effective_rank','sigma'):
            row[name]=group[name].mean()
        theory=higher_order_estimate(int(row['p']),int(row['L']),int(row['d']),int(row['r']))
        row['leading_alignment']=theory['leading_alignment']
        for name in ('numerator','gaussian_trace','norm_moment','alignment','mean_task_alignment'):
            if name not in group:
                continue
            row[name]=group[name].mean()
            # Runs use common probe/task seeds. Without their cross-run
            # covariance, sum(SE)/n is a conservative bound, not RSS(SE)/n.
            row[name+'_mc_se_bound']=group[name+'_se'].sum()/n
            row[name+'_seed_sd']=group[name].std(ddof=1) if n>1 else float('nan')
            row[name+'_se']=row[name+'_seed_sd']/n**.5 if n>1 else row[name+'_mc_se_bound']
            if 'theory_'+name in group:
                row['theory_'+name]=(theory['alignment'] if name=='alignment'
                                    else group['theory_'+name].mean())
                row['ratio_'+name]=row[name]/row['theory_'+name]
                row['mean_seed_ratio_'+name]=group['ratio_'+name].mean()
        row['pooled_moments_alignment']=theory['radial_moment']*row['numerator']/(row['gaussian_trace']*row['norm_moment'])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(roots, output, deep_r2_fixed_root=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    primary_roots=list(roots)
    if deep_r2_fixed_root is not None:
        if len(roots) != 1:
            raise ValueError('The selected decay policy needs one staged root and one fixed root')
        roots=[*roots, deep_r2_fixed_root]
    for root in roots:
        for path in Path(root).glob('new/**/local/events.jsonl'):
            match=re.search(r'D(\d+)_r(\d+)_s(\d+)',str(path))
            if not match:
                continue
            done=path.parent.parent/'done.json'
            if not done.exists() or not json.loads(done.read_text()).get('complete'):
                continue
            L,r,seed=map(int,match.groups())
            if deep_r2_fixed_root is not None:
                if Path(root) == Path(deep_r2_fixed_root) and not fixed_deep_case(L, r):
                    continue  # Unrelated shallow pilots are not part of this grid.
                selected=Path(root) == case_root(primary_roots[0], L, r, deep_r2_fixed_root)
                if selected:
                    validate_policy(json.loads((path.parent.parent/'higher_orders_protocol.json').read_text()), L, r)
            else:
                selected=True
            record_path=path.parent.parent/'measurements/task_1.json'
            record=json.loads(record_path.read_text()) if record_path.exists() else None
            if record:
                config=json.loads((path.parent.parent/'run_manifest.json').read_text())['parameters']
                include_factorial=config['classifier']['kwargs']['trace_include_factorial']
            for line in path.read_text().splitlines():
                event=json.loads(line)
                if not event.get('prefix','').startswith('higher_order/'):
                    continue
                values=event['values'];mode=event['prefix'].rsplit('/',1)[-1]
                for key in values:
                    found=re.fullmatch(r'order_(\d+)_alignment',key)
                    if not found:
                        continue
                    p=int(found[1]);prefix=f'order_{p}_'
                    sigma,prediction=configured_rank_predictions(p,L,r,values)
                    row=dict(L=L,r=r,p=p,d=values['width'],seed=seed,mode=mode,
                             uniform_phi=bool(values.get('uniform_phi',False)),
                             effective_rank=values.get('product_effective_rank',values['rank']),
                             logged_theory_rank=values['rank'],sigma=sigma,source=str(path))
                    row['leading_alignment']=prediction['leading_alignment']
                    row['selected_for_grid']=selected
                    if record:
                        row.update(old_weight_decay=config['optimizer']['kwargs']['init_weight_decay'],
                                   old_decay_switch_epoch=config.get('dln_old_decay_switch_epoch', 0),
                                   old_final_weight_decay=config.get('dln_old_final_weight_decay'))
                    sampled=record['measurements'][str(p)] if record else None
                    if record:
                        row.update(weight_sha256=record['metadata']['weight_sha256'],
                                   measurement_record=str(record_path))
                    for name in ('target_singular_cv','target_effective_rank','max_layer_tail_energy',
                                 'layer_energy_over_ideal','product_target_relative_error',
                                 'new_task_samples','trace_samples'):
                        row[name]=values.get(name)
                    if row['layer_energy_over_ideal'] is not None:
                        row['layer_energy_over_ideal'] *= (values['rank']/r)**(1-1/L)
                    for name in ('numerator','gaussian_trace','norm_moment','alignment'):
                        scale=(1/math.factorial(p) if sampled and include_factorial and name in ('numerator','gaussian_trace') else 1.)
                        row[name]=(sampled[name]*scale if sampled else values[prefix+name])
                        row[name+'_se']=(sampled[name+'_se']*scale if sampled else values[prefix+name+'_se'])
                        predicted=prediction.get(name)
                        if predicted is not None:
                            row['theory_'+name]=predicted;row['ratio_'+name]=row[name]/predicted
                    for name in ('mean_task_alignment','mean_task_alignment_se'):
                        if sampled:
                            row[name]=sampled[name]
                        elif prefix+name in values:
                            row[name]=values[prefix+name]
                    rows.append(row)
    frame=pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('No completed higher-order diagnostics found')
    frame.to_csv(output/'all_historical_measurements.csv',index=False)
    controls=frame[~frame.selected_for_grid]
    controls.to_csv(output/'protocol_controls.csv',index=False)
    frame=frame[frame.selected_for_grid].copy()
    (output/'protocol_selection.json').write_text(json.dumps(dict(
        policy=('Fixed 1e-3 at L>=12,r=2; staged 133/67 elsewhere' if deep_r2_fixed_root else 'All supplied runs'),
        primary_observations=len(frame), prior_protocol_control_observations=len(controls),
        controls=controls[['L','r','seed','source']].drop_duplicates().to_dict('records'),
        note='Primary curves use the declared training rule. All historical observations remain in a separate CSV; no averaging across decay protocols.'),indent=2)+'\n')
    frame.to_csv(output/'trainer_measurements.csv',index=False)
    averaged=average_seeds(frame)
    averaged.to_csv(output/'seed_averages.csv',index=False)
    expected=averaged[averaged['mode']=='expected_new_task']
    expected.to_csv(output/'expected_measurements.csv',index=False)
    plot_results([output/'expected_measurements.csv'],output/'expected')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for p,part in averaged.groupby('p'):
        fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
        for L,group in part.groupby('L'):
            means=group[group['mode']=='expected_new_task'].sort_values('r')
            line,=ax.loglog(means.r,means.theory_alignment,label=f'L={L} full estimate')
            ax.errorbar(means.r,means.alignment,yerr=means.alignment_se,fmt='o',color=line.get_color())
            concrete=group[group['mode']=='concrete_new_task'].sort_values('r')
            ax.loglog(concrete.r,concrete.alignment,'x',color=line.get_color(),label=f'L={L} concrete task')
        ax.set(xlabel='configured rank r',ylabel='higher-order alignment',title=f'Trainer p={p}; circles: expected new tasks')
        ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
        fig.savefig(output/f'trainer_p{p}.png',dpi=150);fig.savefig(output/f'trainer_p{p}.pdf')
        plt.close(fig)
    print(expected.groupby(['L','p'])['ratio_alignment'].agg(['min','median','max']).to_string())
    return frame


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('roots',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--deep-r2-fixed-root',type=Path)
    args=parser.parse_args()
    summarize(args.roots,args.output,args.deep_r2_fixed_root)
