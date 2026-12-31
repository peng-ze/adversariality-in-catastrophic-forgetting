"""Paper figures from completed native analyses; no training or new HVPs.

Each fixed old model defines its own Hessian. Average new tasks inside that
model first, then show mean/std across old seeds; keep individual points too.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEYS=['depth','rank','old_seed','lr','method']
COLORS={'gd':'#1f77b4','sgd':'#d95f02'}
TERMS={'old_forgetting':('actual','black'),'old_first_order':('first order','#1f77b4'),
       'old_second_order':('second order','#2ca02c'),'old_random_second_order':('random','#d95f02')}


def panels(depths,ranks,title):
    fig,axes=plt.subplots(len(depths),len(ranks),squeeze=False,
                          figsize=(max(8,3.3*len(ranks)),max(4,2.8*len(depths))))
    fig.suptitle(title,y=.997)
    for i,depth in enumerate(depths):
        for j,rank in enumerate(ranks):
            ax=axes[i,j];ax.grid(alpha=.2)
            if i==0:ax.set_title(f'r = {rank}')
            if j==0:ax.set_ylabel(f'D = {depth}')
    return fig,axes


def save(fig,path,handles):
    for ax in fig.axes:
        if not ax.has_data() and not ax.texts:ax.text(.5,.5,'pending',ha='center',transform=ax.transAxes)
    fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.96),
               ncol=min(4,len(handles)),frameon=False)
    fig.tight_layout(rect=(0,0,1,.83 if len(fig.axes)<=5 else .92))
    for suffix in ['png','pdf']:fig.savefig(path.with_suffix('.'+suffix),dpi=170)
    plt.close(fig)


def curve(ax,frame,x,y,label,color,handles,step=False):
    # A std across old-model means respects the nested old/new task design.
    old=frame.groupby(['old_seed',x])[y].mean().reset_index()
    g=old.groupby(x)[y].agg(['mean','std'])
    if g.empty:return
    line,=ax.plot(g.index,g['mean'],label=label,c=color,lw=1.4,drawstyle='steps-post' if step else 'default')
    ax.fill_between(g.index,g['mean']-g['std'].fillna(0),g['mean']+g['std'].fillna(0),color=color,alpha=.18,step='post' if step else None)
    handles[label]=line


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--depths',nargs='+',type=int,default=[4,6,8,10]);p.add_argument('--ranks',nargs='+',type=int,default=[2,4,6,8,10])
    p.add_argument('--old-seeds',nargs='+',type=int,default=[1,2,3,4,5]);p.add_argument('--new-seeds',nargs='+',type=int,default=[11100])
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--sources-from',type=Path,help='Reuse a saved source.json sample list while the training grid continues')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    first=[];trajectories=[];higher=[];cdfs=[];sources=[];seen=set();protocols={}
    # Fix the observed sample set when reviewing or redrawing a partial grid.
    paths=(map(Path,json.loads(a.sources_from.read_text())['sources']) if a.sources_from
           else a.root.glob('D*/n*/lr*/*/done.json'))
    for path in sorted(paths):
        done=json.loads(path.read_text())
        if not {'bounds','higher','cdf'}<=set(done['sections']):continue
        run=Path(done['run']);cfg=json.loads((run/'run_manifest.json').read_text())['parameters']
        assert json.loads((run/'done.json').read_text())['complete']
        method=path.parent.name
        assert method in COLORS and cfg['classifier']['name']=='DLNFinetune'
        assert bool(cfg['classifier']['kwargs']['full_batch'])==(method=='gd')
        keys=dict(depth=2*(cfg['backbone']['kwargs']['depth']+1),rank=cfg['tasks']['mnist']['rank'],
                  old_seed=cfg['seed'],new_seed=cfg['dln_new_seed'],lr=cfg['optimizer']['kwargs']['inc_lr'],method=method)
        if keys['depth'] not in a.depths or keys['rank'] not in a.ranks or keys['old_seed'] not in a.old_seeds or keys['new_seed'] not in a.new_seeds:continue
        identity=tuple(keys.values());assert identity not in seen,'Duplicate run';seen.add(identity)
        old_path=Path(done['old_output']);protocol=json.loads((old_path/'protocol.json').read_text())
        assert protocol==done['protocol']
        old_key=tuple(keys[k] for k in ['depth','rank','old_seed'])
        assert protocols.setdefault(old_key,protocol)==protocol,'Different old model within a paired group'
        metrics=pd.read_csv(run/'metrics.csv');metrics=metrics[metrics.step<=a.steps]
        assert set(range(1,a.steps+1))<=set(metrics.step),'Missing early-step measurements'
        trajectories.append(metrics.assign(**keys));row=metrics[metrics.step==1].iloc[0]
        bounds=json.loads((old_path/'bounds.json').read_text())
        quadratic=row.old_second_order-row.old_first_order;random=row.old_random_second_order
        assert random>0 and np.isclose(quadratic/random,row.alpha,rtol=1e-8)
        first.append(dict(**keys,alpha=row.alpha,quadratic=quadratic,random=random,
                          bound=bounds['bounds']['tightened3_target_both_parts'],log_update_energy=row.log_update_energy))
        higher.append(pd.read_csv(path.parent/'higher_order_alignment.csv').assign(**keys))
        cdfs.append(pd.read_csv(path.parent/'hessian_cdf.csv').assign(**keys))
        sources.append(str(path))
    if not first:raise ValueError('No completed paper analyses')
    first=pd.DataFrame(first);time=pd.concat(trajectories,ignore_index=True);high=pd.concat(higher,ignore_index=True);cdf=pd.concat(cdfs,ignore_index=True)
    assert first.lr.nunique()==1,'Plot each learning-rate protocol separately'
    first.to_csv(a.output/'first_step_individual.csv',index=False)
    old=first.groupby(KEYS).agg(quadratic=('quadratic','sum'),random=('random','sum'),bound=('bound','first'),
                               mean_individual_alpha=('alpha','mean'),new_tasks=('new_seed','nunique')).reset_index()
    # Retain the CSV field for compatibility; finite samples estimate the ratio.
    old['ratio_of_expectations']=old.quadratic/old.random
    old.to_csv(a.output/'first_step_per_old_model.csv',index=False)
    # Keep the report's sample counts in sync, including incomplete GD/SGD pairs.
    old[['depth','rank','old_seed','method','new_tasks']].to_csv(a.output/'new_task_counts_per_old_model.csv',index=False)
    coverage=first.groupby(['depth','rank','method']).agg(runs=('alpha','size'),old_models=('old_seed','nunique')).reset_index()
    coverage.to_csv(a.output/'coverage.csv',index=False)
    expected=len(a.depths)*len(a.ranks)*len(a.old_seeds)*len(a.new_seeds)*2
    partial=len(first)!=expected;prefix='PARTIAL: ' if partial else ''
    for method in COLORS:
        part=time[time.method==method]
        if part.empty:continue
        fig,axs=panels(a.depths,a.ranks,prefix+method.upper()+' forgetting: mean +/- std across old models');handles={}
        for i,d in enumerate(a.depths):
            for j,r in enumerate(a.ranks):
                cell=part[(part.depth==d)&(part['rank']==r)];ax=axs[i,j]
                for field,(label,color) in TERMS.items():curve(ax,cell,'step',field,label,color,handles)
                if cell.empty:ax.text(.5,.5,'pending',ha='center',transform=ax.transAxes)
                ax.set_xlabel('new-task step')
        save(fig,a.output/f'forgetting_{method}',handles)
    fig,axs=panels(a.depths,a.ranks,prefix+'First-step alignment; markers are individual old models');handles={}
    for i,d in enumerate(a.depths):
        for j,r in enumerate(a.ranks):
            ax=axs[i,j];cell=old[(old.depth==d)&(old['rank']==r)]
            for method,color in COLORS.items():
                g=cell[cell.method==method]
                if g.empty:continue
                points=ax.scatter(g.bound,g.ratio_of_expectations,c=color,marker='o' if method=='gd' else 'x',label=method.upper(),alpha=.7)
                handles[method.upper()]=points
            if len(cell):
                low=min(cell.bound.min(),cell.ratio_of_expectations.min());upper=max(cell.bound.max(),cell.ratio_of_expectations.max())
                line,=ax.plot([low,upper],[low,upper],c='black',ls='--');handles['equality']=line
            ax.set_xlabel('original full bound formula')
    save(fig,a.output/'bound_scatter',handles)
    # Fig. 2 depth dependence and Fig. 4 rank dependence use the same old-model ratios.
    for varying,fixed,values,filename in [('depth','rank',a.ranks,'alignment_depth'),('rank','depth',a.depths,'alignment_rank')]:
        fig,axes=plt.subplots(1,len(values),squeeze=False,figsize=(max(8,3.4*len(values)),4.3));handles={}
        fig.suptitle(prefix+'First-step alignment: empirical ratio per old model',y=.997)
        for ax,value in zip(axes[0],values):
            cell=old[old[fixed]==value]
            for method,color in COLORS.items():
                g=cell[cell.method==method]
                if g.empty:continue
                summary=g.groupby(varying).ratio_of_expectations.agg(['mean','std'])
                line=ax.errorbar(summary.index,summary['mean'],yerr=summary['std'].fillna(0),c=color,
                                 marker='o' if method=='gd' else 's',capsize=3,label=method.upper())
                handles[method.upper()]=line
                ax.scatter(g[varying],g.ratio_of_expectations,c=color,marker='.' if method=='gd' else 'x',alpha=.35)
            bound=cell.groupby(varying).bound.mean()
            if len(bound):
                line,=ax.plot(bound.index,bound.values,c='black',ls='--',marker='D',mfc='none');handles['original bound formula']=line
            ax.set(title=f'{fixed} = {value}',xlabel=varying,ylabel='alpha',xticks=a.depths if varying=='depth' else a.ranks);ax.grid(alpha=.2)
        save(fig,a.output/filename,handles)
    for method,color in COLORS.items():
        fig,axs=panels(a.depths,a.ranks,prefix+method.upper()+' higher-order absolute alignment');handles={}
        sub=high[high.method==method]
        # E|Taylor term| / E[random absolute term] inside each old Hessian.
        sub=sub.assign(absolute_term=sub.term.abs())
        grouped=sub.groupby(KEYS+['order'])[['absolute_term','absolute_isotropic_term']].sum().reset_index()
        grouped['alignment']=grouped.absolute_term/grouped.absolute_isotropic_term
        grouped.to_csv(a.output/f'higher_per_old_{method}.csv',index=False)
        for i,d in enumerate(a.depths):
            for j,r in enumerate(a.ranks):
                ax=axs[i,j];cell=grouped[(grouped.depth==d)&(grouped['rank']==r)]
                curve(ax,cell,'order','alignment',method.upper(),color,handles)
                ax.set(yscale='log',xlabel='Taylor order p')
        save(fig,a.output/f'higher_{method}',handles)
    for method in COLORS:
        fig,axs=panels(a.depths,a.ranks,prefix+method.upper()+' first-update spectral CDF');handles={}
        for i,d in enumerate(a.depths):
            for j,r in enumerate(a.ranks):
                ax=axs[i,j];cell=cdf[(cdf.depth==d)&(cdf['rank']==r)&(cdf.method==method)]
                if cell.empty:continue
                scale=cell.eigenvalue.abs().max();threshold=scale*1e-5
                grid=np.unique(np.r_[-np.geomspace(threshold,scale,160)[::-1],np.linspace(-threshold,threshold,201),np.geomspace(threshold,scale,220)])
                for kind,label,color in [('new_update','first update','#9467bd'),('isotropic','isotropic','#8c564b')]:
                    sampled=[]
                    for (seed,new,probe),g in cell[cell.kind==kind].groupby(['old_seed','new_seed','probe']):
                        g=g.sort_values('eigenvalue');cumulative=np.r_[0,g.weight.cumsum().values]
                        values=cumulative[np.searchsorted(g.eigenvalue.values,grid,side='right')]
                        sampled.append(pd.DataFrame(dict(old_seed=seed,eigenvalue=grid,cdf=values)))
                    curve(ax,pd.concat(sampled),'eigenvalue','cdf',label,color,handles,step=True)
                ax.set_xscale('symlog',linthresh=threshold)
                ax.set_xticks([-scale,0,scale],labels=[f'{-scale:.1e}','0',f'{scale:.1e}']);ax.set(ylim=(-.02,1.02),xlabel='old-Hessian eigenvalue')
        save(fig,a.output/f'cdf_{method}',handles)
    (a.output/'source.json').write_text(json.dumps(dict(sources=sources,runs=len(first),expected_runs=expected,partial=partial,
        depths=a.depths,ranks=a.ranks,old_seeds=a.old_seeds,new_seeds=a.new_seeds,
        dispersion='std of old-model means after averaging new tasks; one old model has no estimable std',
        bound_caveat='Original formula assumes balance/exact fit; not asserted rigorous for arbitrary trained weights',
        high_order='ratio of mean absolute terms; distinct from signed isotropic alignment'),indent=2)+'\n')
    print(json.dumps(dict(runs=len(first),expected=expected,partial=partial)))


if __name__=='__main__':main()
