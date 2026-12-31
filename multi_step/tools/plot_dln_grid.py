"""Depth x rank panels and paired endpoint evidence from saved DLN metrics.

Legacy input is explicitly labelled historical. Native input comes from run
manifests, so no depth/rank is hard-coded into an analysis case.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS={'DLNFinetune':'gd','SecondOrderApproximatedLossLandscape':'quadratic','PrincipalSpaceOnly':'principal'}
COLORS={'gd':'#1f77b4','quadratic':'#d95f02','principal':'#2ca02c'}


def main():
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='*',type=Path)
    p.add_argument('--legacy-csv',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--depths',nargs='+',type=int,default=[4,6,8,10]);p.add_argument('--ranks',nargs='+',type=int,default=[2,4,6,8,10])
    p.add_argument('--expected-pairs',type=int,default=5)
    # Historical extra new seeds can coexist with the current single-seed grid.
    p.add_argument('--new-seeds',nargs='+',type=int,default=[11100]);a=p.parse_args()
    if a.legacy_csv and a.roots:raise ValueError('Plot historical and native protocols separately')
    a.output.mkdir(parents=True,exist_ok=True)
    frames=[];modes=[];learning_rates=[]
    if a.legacy_csv:
        frame=pd.read_csv(a.legacy_csv)
        frame=frame[(frame.phase=='main') & frame.depth.isin([4,6,8,10]) & frame.method.isin(COLORS) & np.isclose(frame.lr,.1)]
        frame=frame[frame.new_seed.isin(a.new_seeds)]
        frames.append(frame.rename(columns={'cumulative_alpha_full':'alpha','delta_outside_principal':'outside_principal'}))
    for root in a.roots:
        for path in root.rglob('metrics.csv'):
            if not (path.parent/'done.json').exists():continue
            cfg=json.loads((path.parent/'run_manifest.json').read_text())['parameters']
            method=METHODS.get(cfg['classifier']['name'],cfg['classifier']['name'])
            constraint=cfg['classifier']['kwargs'].get('update_constraint','none')
            if constraint!='none':method+='_'+constraint
            keys=dict(depth=2*(cfg['backbone']['kwargs']['depth']+1),rank=cfg['tasks']['mnist']['rank'],
                      old_seed=cfg['seed'],new_seed=cfg['dln_new_seed'],method=method)
            if keys['new_seed'] not in a.new_seeds or keys['depth'] not in a.depths or keys['rank'] not in a.ranks:continue
            learning_rates.append(cfg['optimizer']['kwargs']['inc_lr'])
            frame=pd.read_csv(path).assign(**keys);frames.append(frame)
            mpath=path.parent/'negative_modes/modes.json'
            if method.startswith('quadratic') and mpath.exists():
                eigen=json.loads(mpath.read_text())
                best=min(eigen,key=lambda row:row['eigenvalue'])
                modes.append(dict(**keys,endpoint_alpha=frame.iloc[-1].alpha,mode_alpha=best['alpha'],
                                  eigenvalue=best['eigenvalue'],residual=best['relative_residual'],
                                  projection_energy=best['endpoint_projection_energy']))
    if not frames:raise ValueError('No complete saved trajectories found')
    if learning_rates and not np.allclose(learning_rates,learning_rates[0]):raise ValueError('Do not pool different new-task learning rates')
    data=pd.concat(frames,ignore_index=True)
    keys=['depth','rank','old_seed','new_seed','method']
    if data.duplicated(keys+['step']).any():raise ValueError('Duplicate trajectories: select one protocol')
    data=data[data.depth.isin(a.depths)&data['rank'].isin(a.ranks)]
    depths=a.depths;ranks=a.ranks;methods=list(data.method.unique())
    extra=[method for method in methods if method not in COLORS]
    colors=dict(COLORS,**{method:plt.get_cmap('tab10')((i+3)%10) for i,method in enumerate(extra)})
    count=data[keys].drop_duplicates().groupby(['depth','rank','method']).size().rename('runs').reset_index()
    expected_methods=list(COLORS) if a.legacy_csv else list(COLORS)+['gd_input_nonprincipal','gd_input_layer','quadratic_input_nonprincipal','quadratic_input_layer']
    full_index=pd.MultiIndex.from_product([depths,ranks,expected_methods],names=['depth','rank','method'])
    count=count.set_index(['depth','rank','method']).reindex(full_index,fill_value=0).reset_index()
    partial=not count.runs.eq(a.expected_pairs).all()
    count.to_csv(a.output/'coverage.csv',index=False)
    for metric,title in [('alpha','Frozen old-Hessian alignment'),('outside_principal','Update energy outside old principal spaces')]:
        fig,axs=plt.subplots(len(depths),len(ranks),figsize=(max(8,3.2*len(ranks)),max(5,2.65*len(depths))),squeeze=False)
        handles={}
        for i,depth in enumerate(depths):
            for j,rank in enumerate(ranks):
                ax=axs[i,j];part=data[(data.depth==depth)&(data['rank']==rank)]
                for method in methods:
                    g=part[part.method==method].groupby('step')[metric].agg(['mean','std'])
                    if g.empty:continue
                    color=colors[method]
                    line,=ax.plot(g.index,g['mean'],label=method,color=color,lw=1.3)
                    ax.fill_between(g.index,g['mean']-g['std'].fillna(0),g['mean']+g['std'].fillna(0),alpha=.15,color=line.get_color())
                    handles[method]=line
                ax.set_xscale('log');ax.grid(alpha=.2)
                if part.empty:ax.text(.5,.5,'pending',ha='center',transform=ax.transAxes)
                if i==0:ax.set_title(f'r = {rank}')
                if j==0:ax.set_ylabel(f'D = {depth}\n'+('alpha' if metric=='alpha' else 'energy fraction'))
                if i==len(depths)-1:ax.set_xlabel('new-task step')
        fig.suptitle(('PARTIAL: ' if partial else '')+title+(' (existing results)' if a.legacy_csv else ''),y=.997)
        fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.973),ncol=min(3,len(handles)),frameon=False)
        fig.tight_layout(rect=(0,0,1,.75 if len(depths)==1 else .90))
        for extension in ['png','pdf']:fig.savefig(a.output/f'{metric}_grid.{extension}',dpi=170)
        plt.close(fig)
    endpoints=data.sort_values('step').groupby(keys).tail(1)
    endpoints.to_csv(a.output/'endpoints.csv',index=False)
    paired=endpoints.pivot(index=keys[:-1],columns='method',values='alpha')
    if {'gd','quadratic','principal'}<=set(paired.columns):
        paired['q_over_gd']=paired.quadratic/paired.gd
        paired['principal_over_gd']=paired.principal/paired.gd
        paired.to_csv(a.output/'paired_endpoints.csv')
        summary=paired.reset_index().groupby(['depth','rank']).agg(n=('q_over_gd','count'),q_over_gd_mean=('q_over_gd','mean'),q_over_gd_min=('q_over_gd','min'),q_over_gd_max=('q_over_gd','max'),fraction_q_above_gd=('q_over_gd',lambda x:float((x.dropna()>1).mean()) if x.notna().any() else np.nan),principal_over_gd_mean=('principal_over_gd','mean'))
        summary.to_csv(a.output/'endpoint_grid_summary.csv');print(summary.to_string())
    if modes:
        points=pd.DataFrame(modes);points.to_csv(a.output/'mode_endpoint_pairs.csv',index=False)
        fig,ax=plt.subplots(figsize=(6,5))
        for method,part in points.groupby('method'):ax.scatter(part.mode_alpha,part.endpoint_alpha,label=method,alpha=.7)
        low=min(points.mode_alpha.min(),points.endpoint_alpha.min());high=max(points.mode_alpha.max(),points.endpoint_alpha.max())
        ax.plot([low,high],[low,high],c='black',ls='--',label='equal alignment')
        ax.set(xlabel='most-negative mode alpha',ylabel='quadratic endpoint alpha');ax.grid(alpha=.2)
        handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False)
        fig.tight_layout(rect=(0,0,1,.9))
        for extension in ['png','pdf']:fig.savefig(a.output/f'mode_endpoint_scatter.{extension}',dpi=170)
        plt.close(fig)
    (a.output/'source.json').write_text(json.dumps(dict(legacy_csv=str(a.legacy_csv) if a.legacy_csv else None,roots=[str(x) for x in a.roots],new_seeds=a.new_seeds,rows=len(data),runs=len(data[keys].drop_duplicates()),partial=partial,expected_runs=len(full_index)*a.expected_pairs,std='empirical across selected old/new seed pairs, not a confidence interval'),indent=2)+'\n')


if __name__=='__main__':main()
