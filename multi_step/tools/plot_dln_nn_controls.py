"""Audit and plot matched native MNIST controls, with optional legacy references."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.model.dln_graph import FrozenDLN
from core.dln_experiment import svd,norm2
from core.dln_variants import blocks


def block_curvature(source,initial,steps,raw):
    """Resolve PP/PN/NP/NN Hessian contributions using the original shared HVP."""
    weights=[w.double().cpu() for w in initial['weights']]
    old=FrozenDLN(weights,initial['old_target'].double().cpu(),initial['coefficient']);bases=[]
    for w in weights:
        u,s,vh=svd(w,full_matrices=False)
        k=int((s.square().cumsum(0)<.95*s.square().sum()).sum())+1
        bases.append((u,vh.mT,k))
    rows=[];summaries=[];labels=['PP','PN','NP','NN']
    for step in steps:
        reference=raw[raw.step==step].iloc[0]
        saved=torch.load(Path(reference.snapshot_directory)/f'step_{step}.pt',weights_only=False,map_location='cpu')
        delta=[d.double() for d in saved['direction']]
        pieces=list(zip(*(blocks(d,b) for d,b in zip(delta,bases))))
        energy=float(norm2(delta));fractions=[float(norm2(v))/energy for v in pieces]
        assert abs(sum(fractions)-1)<1e-8
        hv=[old.hvp(v) for v in pieces]
        scale=initial['dimension']/(initial['trace']*energy)
        terms=np.array([[float(scale*sum((x*h).sum() for x,h in zip(v,hd))) for hd in hv] for v in pieces])
        error=abs(terms.sum()-reference.alpha)/max(abs(reference.alpha),1e-30)
        symmetry=float(np.abs(terms-terms.T).max())/max(abs(reference.alpha),1e-30)
        assert error<1e-8 and symmetry<1e-8
        for i,label in enumerate(labels):
            for j,other in enumerate(labels):
                rows.append(dict(step=step,block_i=label,block_j=other,alpha_contribution=terms[i,j],energy_i=fractions[i],energy_j=fractions[j]))
        summaries.append(dict(step=step,alpha=reference.alpha,PP_weighted_alpha=terms[0,0],
            outside_self=terms[1:,1:].sum(),PP_outside_cross=terms[0,1:].sum()+terms[1:,0].sum(),
            absolute_non_PP_terms=np.abs(terms[1:,:]).sum()+np.abs(terms[0,1:]).sum(),NN_self=terms[3,3],
            reconstruction_relative_error=error,symmetry_relative_error=symmetry,
            current_weight_propagation_efficiency=reference.weight_propagation_efficiency))
    return rows,summaries


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--reference-root',type=Path,help='Optional legacy controls; by default read native sibling gd/quadratic/principal runs')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--curvature-steps',nargs='*',type=int,default=[],help='Optional saved GD checkpoints for a four-block Hessian audit')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    cases=[];summary=[];audits=[];curvature=[];curvature_summary=[];pending=[]
    for path in sorted(a.root.glob('new/D*_r*_s*/n*/scale*/no_nn')):
        if not (path/'done.json').exists():continue
        config=json.loads((path/'run_manifest.json').read_text());cfg=config['parameters']
        seed=cfg['seed'];scale=cfg['dln_nn_scale'];depth=2*(cfg['backbone']['kwargs']['depth']+1);rank=cfg['tasks']['mnist']['rank']
        scale_name=path.parent.name
        # Native .sh output is sufficient for the final figure. Historical data
        # are used only when explicitly requested, never as a silent fallback.
        if a.reference_root is None:
            sources={'GD':path.parent/'gd','quadratic':path.parent/'quadratic',
                     'delayed PP':path.parent/'principal','delayed no-NN':path}
        else:
            reference=a.reference_root/f'strong_D{depth}_lr013_s{seed}'/scale_name
            sources={'GD':reference/'DLNFinetune','quadratic':reference/'SecondOrderApproximatedLossLandscape','delayed PP':reference/'PrincipalSpaceOnly','delayed no-NN':path}
        missing=[name for name,source in sources.items() if not (source/'done.json').exists()]
        if missing:
            pending.append(dict(depth=depth,rank=rank,old_seed=seed,scale=scale,missing_methods=missing))
            continue
        data={}
        for name,source in sources.items():
            assert (source/'done.json').exists(),source
            assert json.loads((source/'done.json').read_text())['complete'],source
            metrics=pd.read_csv(source/'metrics.csv');variants=pd.read_csv(source/'variants.csv')
            raw=variants[variants.condition=='raw'].copy();raw['snapshot_directory']=str(source/'snapshots');data[name]=(metrics,raw)
            assert int(metrics.step.max())==cfg['inc_step']
            other=json.loads((source/'run_manifest.json').read_text())
            for key in ['seed','inc_step','init_epoch','optimizer','lr_scheduler','dln_old_checkpoint',
                        'dln_nn_rank','dln_nn_scale','dln_new_seed','dln_rotation_angle','dln_principal_rotation_angle','dln_channel_scales']:
                assert cfg[key]==other['parameters'][key],(source,key)
            assert config['sources']==other['sources'],source
        # The separately verified 60000-step observation run has the same
        # parameters at its common prefix; retain its extra measured checkpoint.
        observation=(a.reference_root/f'strong_prefix_D{depth}_lr013_s{seed}'/scale_name/'DLNFinetune'
                     if a.reference_root is not None else None)
        added_steps=[]
        if observation is not None and (observation/'done.json').exists():
            observed_config=json.loads((observation/'run_manifest.json').read_text())
            assert config['sources']==observed_config['sources']
            # An identical checkpoint is insufficient if future LR schedules differ.
            main_cfg=json.loads((sources['GD']/'run_manifest.json').read_text())['parameters']
            assert {k:v for k,v in main_cfg.items() if k!='inc_step'}=={k:v for k,v in observed_config['parameters'].items() if k!='inc_step'}
            for key in ['dln_nn_rank','dln_nn_scale','dln_new_seed','dln_rotation_angle','dln_principal_rotation_angle','dln_channel_scales']:
                assert cfg[key]==observed_config['parameters'][key]
            main_files={p.name for p in (sources['GD']/'snapshots').glob('step_*.pt')}
            common=main_files&{p.name for p in (observation/'snapshots').glob('step_*.pt')}
            last_common=max(common,key=lambda name:int(name[5:-3]))
            x=torch.load(observation/'snapshots'/last_common,weights_only=False)['direction']
            y=torch.load(sources['GD']/'snapshots'/last_common,weights_only=False)['direction']
            assert all(torch.equal(u,v) for u,v in zip(x,y))
            extra=pd.read_csv(observation/'variants.csv')
            extra=extra[(extra.condition=='raw')&~extra.step.isin(data['GD'][1].step)].copy()
            extra['snapshot_directory']=str(observation/'snapshots')
            added_steps=[int(x) for x in extra.step]
            data['GD']=(data['GD'][0],pd.concat([data['GD'][1],extra],ignore_index=True).sort_values('step'))
        initial=torch.load(path/'initial.pt',weights_only=False)
        old_initial=torch.load(sources['GD']/'initial.pt',weights_only=False)
        assert all(torch.equal(v,w) for v,w in zip(initial['weights'],old_initial['weights']))
        assert torch.equal(initial['new_target'],old_initial['new_target'])
        switch=cfg['classifier']['kwargs']['constraint_start_step']
        v=torch.load(path/f'snapshots/step_{switch}.pt',weights_only=False)['direction']
        w=torch.load(sources['GD']/f'snapshots/step_{switch}.pt',weights_only=False)['direction']
        prefix_error=max(float((x-y).abs().max()) for x,y in zip(v,w));assert prefix_error==0
        audit=dict(depth=depth,rank=rank,old_seed=seed,scale=scale,steps=cfg['inc_step'],prefix_error=prefix_error,initial_exact=True,target_exact=True,sources_exact=True,additional_observation_steps=added_steps,
                   source_directories={name:str(source) for name,source in sources.items()})
        if a.curvature_steps:
            pieces,totals=block_curvature(sources['GD'],old_initial,a.curvature_steps,data['GD'][1])
            key=dict(depth=depth,rank=rank,old_seed=seed,scale=scale)
            curvature.extend(dict(**row,**key) for row in pieces)
            curvature_summary.extend(dict(**row,**key) for row in totals)
            audit['curvature_steps']=a.curvature_steps
            audit['maximum_curvature_reconstruction_error']=max(row['reconstruction_relative_error'] for row in totals)
        audits.append(audit)
        for name,(metrics,raw) in data.items():
            end=raw[raw.step==cfg['inc_step']].iloc[0];start=raw[raw.step==switch].iloc[0]
            summary.append(dict(depth=depth,rank=rank,old_seed=seed,scale=scale,method=name,alpha_start=start.alpha,alpha_end=end.alpha,
                                alpha_post_switch_ratio=end.alpha/start.alpha,NN_start=start.NN,NN_end=end.NN,half_end=end.half_principal,
                                product_erank_start=start.weight_product_erank_full,product_erank_end=end.weight_product_erank_full,
                                principal_product_erank_end=end.weight_product_erank_principal,NN_fit_end=end.product_NN_fit_coefficient,
                                current_weight_propagation_start=start.weight_propagation_efficiency,
                                current_weight_propagation_end=end.weight_propagation_efficiency,
                                current_weight_propagation_post_switch_min=raw[raw.step>=switch].weight_propagation_efficiency.min()))
        cases.append(((depth,rank,scale,seed),data))
    if not cases:raise ValueError(f'No complete matched no-NN cases yet; pending: {pending}')
    pd.DataFrame(summary).to_csv(a.output/'endpoints.csv',index=False)
    if curvature:
        pd.DataFrame(curvature).to_csv(a.output/'curvature_blocks.csv',index=False)
        pd.DataFrame(curvature_summary).to_csv(a.output/'curvature_summary.csv',index=False)
    (a.output/'audit.json').write_text(json.dumps(dict(complete_cases=len(cases),cases=audits,
        source_mode='native' if a.reference_root is None else 'legacy-reference',pending_cases=pending),indent=2)+'\n')
    groups=sorted(set(key[:3] for key,data in cases))
    fig,axs=plt.subplots(len(groups),4,figsize=(15,3.2*len(groups)),squeeze=False)
    colors={'GD':'#1f77b4','quadratic':'#d95f02','delayed PP':'#2ca02c','delayed no-NN':'#9467bd'}
    markers={'GD':'o','quadratic':'s','delayed PP':'^','delayed no-NN':'x'}
    handles={}
    for i,(depth,rank,scale) in enumerate(groups):
        selected=[data for key,data in cases if key[:3]==(depth,rank,scale)]
        for name in colors:
            metrics=pd.concat([data[name][0] for data in selected],ignore_index=True)
            raw=pd.concat([data[name][1] for data in selected],ignore_index=True)
            for j,(frame,column) in enumerate([(metrics,'alpha'),(raw,'NN'),(raw,'weight_product_erank_full'),(raw,'product_NN_fit_coefficient')]):
                if name=='quadratic' and j==3:continue
                stats=frame.groupby('step')[column].agg(['mean','std']).dropna(subset=['mean'])
                if stats.empty:continue
                ax=axs[i,j];std=stats['std'].fillna(0)
                if j==0:
                    line,=ax.plot(stats.index,stats['mean'],color=colors[name],label=name,
                                  ls='--' if name=='delayed no-NN' else '-',lw=1.3)
                    ax.fill_between(stats.index,stats['mean']-std,stats['mean']+std,color=colors[name],alpha=.15)
                    handles[name]=line
                else:
                    # Geometric change points are not inferred between saved snapshots.
                    ax.errorbar(stats.index,stats['mean'],yerr=std,fmt=markers[name],ms=4,capsize=2,color=colors[name])
        for j,ax in enumerate(axs[i]):
            ax.grid(alpha=.2)
            if j==0:ax.set_xscale('log')
            else:ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
            if i==0:ax.set_title(['old-Hessian alignment','pure NN update fraction','full product erank','NN target fit coefficient'][j])
            if i==len(groups)-1:ax.set_xlabel('new-task step')
        axs[i,0].set_ylabel(f'D{depth}, r{rank}, NN {scale:g}\n{len(selected)} old model'+('s' if len(selected)>1 else ''))
    single=all(sum(key[:3]==group for key,data in cases)==1 for group in groups)
    fig.suptitle('MNIST PP + NN target: '+('individual old-model trajectories' if single
                 else 'mean +/- std across old models'),y=.999)
    fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.955),ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    for ext in ['png','pdf']:fig.savefig(a.output/f'nn_controls.{ext}',dpi=180)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':main()
