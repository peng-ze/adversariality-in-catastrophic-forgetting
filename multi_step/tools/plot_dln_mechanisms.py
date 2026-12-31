"""Paired causal diagnostics from saved native DLN runs; no training or HVP.

Geometry is shown at measured checkpoints only. The per-layer mean and the
erank of a matrix product are distinct observables, both explicitly labelled.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_dln_grid import METHODS,COLORS

KEYS=['depth','rank','old_seed','new_seed','method']
LABELS={'gd':'GD','quadratic':'Q','principal':'PrincipalOnly',
        'gd_input_nonprincipal':'GD: freeze input N','quadratic_input_nonprincipal':'Q: freeze input N',
        'gd_input_layer':'GD: freeze input layer','quadratic_input_layer':'Q: freeze input layer'}
METRICS={'PP':'Update PP energy fraction','input_pn':'First-layer PN energy fraction',
         'other_outside':'Outside PP except first-layer PN','NN':'Update NN energy fraction',
         'weight_product_erank_full':'Full weight-product erank',
         'weight_product_erank_principal':'Product of old-PP weight blocks: erank',
         'mean_layer_erank_full':'Mean of per-layer full-weight eranks',
         'mean_layer_erank_principal':'Mean of per-layer old-PP weight eranks',
         'weight_propagation_efficiency':'Current weights: ordered-product propagation efficiency',
         'update_old_context_efficiency':'Updates in old contexts: propagation efficiency',
         'update_propagation_coherence':'Updates in old contexts: cross-layer coherence',
         'optimal_propagated_energy_per_update_energy':'Ordered-spectrum propagation energy per update energy',
         'mean_layer_update_erank_principal':'Mean per-layer old-PP update erank',
         'PP_update_old_context_efficiency':'PP update only: old-context propagation efficiency',
         'PP_update_propagation_coherence':'PP update only: cross-layer coherence',
         'PP_optimal_propagated_energy_per_update_energy':'PP update only: ordered-spectrum propagation gain',
         'log_new_loss':'Log physical new-task loss'}


def panels(depths,ranks,title):
    fig,axes=plt.subplots(len(depths),len(ranks),squeeze=False,
                          figsize=(max(9,3.3*len(ranks)),max(5,2.8*len(depths))))
    fig.suptitle(title,y=.999)
    for i,d in enumerate(depths):
        for j,r in enumerate(ranks):
            ax=axes[i,j];ax.grid(alpha=.2)
            if i==0:ax.set_title(f'r = {r}')
            if j==0:ax.set_ylabel(f'D = {d}')
    return fig,axes


def finish(fig,path,handles):
    for ax in fig.axes:
        if not ax.has_data():ax.text(.5,.5,'pending',ha='center',transform=ax.transAxes)
    if handles:
        fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.98),
                   ncol=min(3,len(handles)),frameon=False)
    fig.tight_layout(rect=(0,0,1,.75 if len(fig.axes)<=5 else .90))
    for extension in ['png','pdf']:fig.savefig(path.with_suffix('.'+extension),dpi=170)
    plt.close(fig)


def measured(ax,frame,metric,label,color,handles,marker='o'):
    g=frame.groupby('step')[metric].agg(['mean','std']).dropna(subset=['mean'])
    if g.empty:return
    # No interpolation across unsampled intervals; std is descriptive across runs.
    handle=ax.errorbar(g.index,g['mean'],yerr=g['std'].fillna(0),fmt=marker,ms=4,
                       c=color,capsize=2,alpha=.85,label=label)
    handles[label]=handle


def alignment_trajectories(traces,output,depths,ranks,prefix='PARTIAL: '):
    """Compare all three main methods using dense alpha records on matched tasks."""
    keys=[k for k in KEYS if k!='method']+['step']
    paired=traces[traces.method.isin(['gd','quadratic','principal'])].copy()
    assert not paired.duplicated(keys+['method']).any()
    paired=paired[paired.groupby(keys).method.transform('nunique').eq(3)]
    if paired.empty:return
    paired[keys+['method','alpha']].to_csv(output/'paired_alignment_trajectories.csv',index=False)
    for early in [False,True]:
        data=paired[paired.step<=200] if early else paired
        title='GD / Q / PrincipalOnly alignment'+(' (first 200 steps)' if early else '')
        fig,axes=panels(depths,ranks,prefix+title);handles={}
        for i,d in enumerate(depths):
            for j,r in enumerate(ranks):
                ax=axes[i,j];cell=data[(data.depth==d)&(data['rank']==r)]
                for method,style,marker in [('gd','-','o'),('quadratic','--','s'),('principal',':','^')]:
                    # First average new tasks within each fixed old model, then
                    # display the old-model mean/std; default has one new seed.
                    old=cell[cell.method==method].groupby(['old_seed','step']).alpha.mean().reset_index()
                    g=old.groupby('step').alpha.agg(['mean','std'])
                    if g.empty:continue
                    line,=ax.plot(g.index,g['mean'],color=COLORS[method],ls=style,marker=marker,
                                  ms=3,markevery=max(1,len(g)//12),label=LABELS[method])
                    ax.fill_between(g.index,g['mean']-g['std'].fillna(0),
                                    g['mean']+g['std'].fillna(0),color=COLORS[method],alpha=.16)
                    handles[LABELS[method]]=line
                if len(cell):ax.text(.98,1.02,f'n = {cell.old_seed.nunique()}',ha='right',fontsize=8,transform=ax.transAxes)
                if not early:ax.set_xscale('log')
                ax.set_xlabel('new-task step')
        finish(fig,output/('alignment_early_grid' if early else 'alignment_grid'),handles)


def learning_comparison(raw,output,depths,ranks,prefix='PARTIAL: '):
    """Show GD/PP learning and alignment on the same tasks and measured steps."""
    keys=[k for k in KEYS if k!='method']+['step']
    paired=raw[raw.method.isin(['gd','principal'])].copy()
    assert not paired.duplicated(keys+['method']).any()
    paired=paired[paired.groupby(keys).method.transform('nunique').eq(2)]
    if paired.empty:return
    # Average physical losses, not their logarithms; exclude Q's unbounded
    # physical loss from these axes so the learning comparison stays visible.
    paired['new_loss']=np.exp(paired.log_new_loss)
    assert np.isfinite(paired.new_loss).all()
    paired[keys+['method','alpha','log_new_loss','new_loss']].to_csv(output/'gd_principal_learning.csv',index=False)
    for metric,title in [('new_loss','physical new-task loss'),('alpha','old-Hessian alignment')]:
        fig,axes=panels(depths,ranks,prefix+'GD vs PrincipalOnly: '+title);handles={}
        for i,d in enumerate(depths):
            for j,r in enumerate(ranks):
                ax=axes[i,j];cell=paired[(paired.depth==d)&(paired['rank']==r)]
                for method,marker in [('gd','o'),('principal','^')]:
                    measured(ax,cell[cell.method==method],metric,LABELS[method],COLORS[method],handles,marker)
                if len(cell):
                    n=len(cell[keys[:-1]].drop_duplicates())
                    ax.text(.98,1.02,f'n = {n}',ha='right',fontsize=8,transform=ax.transAxes)
                ax.set_xscale('log');ax.set_xlabel('measured new-task step')
        finish(fig,output/('gd_principal_'+metric),handles)


def input_controls(data,output,depths,ranks,prefix='PARTIAL: ',expected_pairs=5):
    """Compare post-hoc filters with training freezes on identical task pairs."""
    keys=['depth','rank','old_seed','new_seed','step']
    controls=[('','raw','baseline'),('','remove_input_nonprincipal','filter input N'),
              ('','remove_input_layer','filter input layer'),
              ('_input_nonprincipal','raw','freeze input N'),
              ('_input_layer','raw','freeze input layer')]
    tables=[]
    for method in ['gd','quadratic']:
        parts=[]
        for suffix,condition,label in controls:
            part=data[(data.method==method+suffix)&(data.condition==condition)]
            parts.append(part[keys+['alpha']].assign(control=label,method=method))
        table=pd.concat(parts,ignore_index=True)
        assert not table.duplicated(keys+['control']).any()
        # A missing freeze must not change the sample population of its baseline.
        table['matched_four_controls']=table.groupby(keys).control.transform('nunique').eq(5)
        tables.append(table)
        for matched in [False,True]:
            labels=[c[2] for c in controls[:3 if not matched else 5]]
            plot=table[table.matched_four_controls] if matched else table[table.control.isin(labels)]
            plot=plot[plot.groupby(keys).control.transform('nunique').eq(len(labels))]
            # Main methods can be complete while their training freezes are absent.
            # Judge this comparison on every measured point in its own paired cohort.
            grid=pd.MultiIndex.from_product([depths,ranks,sorted(data.step.unique())],names=['depth','rank','step'])
            counts=plot[plot.control=='baseline'].groupby(['depth','rank','step']).size().reindex(grid,fill_value=0)
            plot_prefix=prefix or ('' if counts.eq(expected_pairs).all() else 'PARTIAL: ')
            title='four input controls, matched task pairs' if matched else 'post-hoc input filters'
            fig,axes=panels(depths,ranks,plot_prefix+LABELS[method]+': '+title);handles={}
            for i,d in enumerate(depths):
                for j,r in enumerate(ranks):
                    ax=axes[i,j];cell=plot[(plot.depth==d)&(plot['rank']==r)]
                    for k,label in enumerate(labels):
                        measured(ax,cell[cell.control==label],'alpha',label,
                                 plt.get_cmap('tab10')(k),handles,['o','s','^','D','x'][k])
                    if len(cell):
                        counts=cell[cell.control=='baseline'].groupby('step').size()
                        count=str(counts.min()) if counts.min()==counts.max() else f'{counts.min()}–{counts.max()}'
                        ax.text(.98,1.02,'n = '+count,ha='right',fontsize=8,transform=ax.transAxes)
                    ax.set_xscale('log');ax.set_xlabel('measured new-task step')
                    # Keep pending cells on the measured time range as well.
                    ax.set_xlim(.8,max(10,float(data.step.max()))*1.25)
            name=method+('_four_input_controls' if matched else '_input_filters')
            finish(fig,output/name,handles)
    table=pd.concat(tables,ignore_index=True)
    table.to_csv(output/'input_control_values.csv',index=False)
    table.groupby(['depth','rank','method','control','step']).agg(
        runs=('alpha','size'),matched_runs=('matched_four_controls','sum')).to_csv(output/'input_control_coverage.csv')
    return table


def depth_factor_pairs(endpoints):
    """Exact paired decomposition; energy dilution and PP coherence are distinct."""
    rows=[];keys=['depth','rank','old_seed','new_seed','steps']
    for suffix in ['', '_input_nonprincipal', '_input_layer']:
        methods=['gd'+suffix,'quadratic'+suffix]
        data=endpoints[endpoints.method.isin(methods)]
        for identity,cell in data.groupby(keys):
            indexed=cell.set_index(['method','condition'])
            if not all((m,c) in indexed.index for m in methods for c in ['raw','principal']):continue
            row=dict(zip(keys,identity));row['constraint']=suffix.lstrip('_') or 'none'
            for name,method in zip(['gd','q'],methods):
                raw=indexed.loc[(method,'raw')];pp=indexed.loc[(method,'principal')]
                for field,column in [('alpha','alpha'),('PP','PP'),('input_pn','input_pn')]:row[name+'_'+field]=float(raw[column])
                for field,column in [('PP_alpha','alpha'),('PP_GN','alpha_gauss_newton'),('K','optimal_propagated_energy_per_update_energy'),('eta','update_old_context_efficiency'),('C','update_propagation_coherence')]:row[name+'_'+field]=float(pp[column])
            # A zero factor makes multiplicative attribution undefined. Preserve
            # that pair and its raw values rather than dropping a counterexample.
            denominators=[row[n+'_'+f] for n in ['gd','q'] for f in ['alpha','PP','PP_alpha','PP_GN','K','eta','C']]
            row['factorization_defined']=all(np.isfinite(v) and abs(v)>1e-250 for v in denominators)
            if row['factorization_defined']:
                for field in ['alpha','PP','PP_alpha','K','eta','C']:row[field+'_ratio']=row['q_'+field]/row['gd_'+field]
                row['residual_ratio']=(row['q_PP_alpha']/row['q_PP_GN'])/(row['gd_PP_alpha']/row['gd_PP_GN'])
                row['outside_correction_ratio']=(row['q_alpha']/(row['q_PP']*row['q_PP_alpha']))/(row['gd_alpha']/(row['gd_PP']*row['gd_PP_alpha']))
                row['PP_GN_diagonal_ratio']=(row['q_PP_GN']/row['q_C'])/(row['gd_PP_GN']/row['gd_C'])
                predicted=np.prod([row[f+'_ratio'] for f in ['PP','K','eta','C','residual','outside_correction']])
                row['reconstruction_relative_error']=abs(predicted/row['alpha_ratio']-1)
                assert row['reconstruction_relative_error']<1e-8,'Paired old-Hessian normalization differs'
            rows.append(row)
    return pd.DataFrame(rows)


def restoration_effects(endpoints,output,depths,ranks,prefix='PARTIAL: '):
    """Show paired intervention effects, without a target initial-alpha tolerance."""
    keys=KEYS+['steps']
    interventions={'quadratic':[('raw','remove_input_pn','Remove first PN'),
                                ('remove_input_pn','restore_after_input_pn','Then restore directions')],
                   'principal':[('principal','restore_principal','Restore PP directions')]}
    tables=[]
    for method,stages in interventions.items():
        sub=endpoints[endpoints.method==method]
        fig,axes=panels(depths,ranks,prefix+LABELS[method]+': alpha before vs after intervention');handles={}
        parts=[]
        for before,after,label in stages:
            left=sub[sub.condition==before][keys+['alpha']].rename(columns={'alpha':'before_alpha'})
            right=sub[sub.condition==after][keys+['alpha']].rename(columns={'alpha':'after_alpha'})
            pair=left.merge(right,on=keys,validate='one_to_one').assign(intervention=label)
            assert len(pair)==len(left)==len(right),'Missing paired intervention'
            pair['gain']=pair.after_alpha/pair.before_alpha.replace(0,np.nan)
            pair['difference']=pair.after_alpha-pair.before_alpha
            parts.append(pair)
        data=pd.concat(parts,ignore_index=True);tables.append(data)
        for i,d in enumerate(depths):
            for j,r in enumerate(ranks):
                ax=axes[i,j];cell=data[(data.depth==d)&(data['rank']==r)]
                for k,(_,_,label) in enumerate(stages):
                    g=cell[cell.intervention==label]
                    if len(g):handles[label]=ax.scatter(g.before_alpha,g.after_alpha,s=36,
                        marker=['o','^'][k],color=plt.get_cmap('tab10')(k),alpha=.8)
                if len(cell):
                    values=cell[['before_alpha','after_alpha']].to_numpy()
                    assert np.isfinite(values).all()
                    lo,hi=values.min(),values.max()
                    if lo>0:
                        ax.set_xscale('log');ax.set_yscale('log');lo*=.8;hi*=1.25
                        ticks=np.geomspace(lo,hi,3)
                    else:
                        span=max(hi-lo,1.);lo-=.05*span;hi+=.05*span
                        ticks=np.linspace(lo,hi,3)
                    line,=ax.plot([lo,hi],[lo,hi],ls='--',color='black');handles['No change']=line
                    ax.set(xlim=(lo,hi),ylim=(lo,hi))
                    ax.minorticks_off()
                    ax.set_xticks(ticks,[f'{v:.3g}' for v in ticks])
                    ax.set_yticks(ticks,[f'{v:.3g}' for v in ticks])
                    ax.text(.98,1.02,f'n = {len(cell[keys].drop_duplicates())}',ha='right',fontsize=8,transform=ax.transAxes)
                ax.set_xlabel('alpha before intervention')
                if j==0:ax.set_ylabel(f'D = {d}\nalpha after intervention')
        finish(fig,output/(method+'_restoration_effect'),handles)
    pd.concat(tables,ignore_index=True).to_csv(output/'paired_restoration_effects.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--depths',nargs='+',type=int,default=[4,6,8,10]);p.add_argument('--ranks',nargs='+',type=int,default=[2,4,6,8,10])
    p.add_argument('--methods',nargs='+',choices=list(LABELS),default=list(LABELS));p.add_argument('--expected-pairs',type=int,default=5)
    p.add_argument('--new-seeds',nargs='+',type=int,default=[11100])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    frames=[];layers=[];traces=[];endpoints=[];modes=[];sources=[];seen=set();old_hashes={};learning_rates=[]
    for path in sorted(a.root.rglob('run_manifest.json')):
        folder=path.parent
        if not (folder/'done.json').exists() or not (folder/'variants.csv').exists():continue
        done=json.loads((folder/'done.json').read_text());manifest=json.loads(path.read_text());cfg=manifest['parameters']
        if not done.get('complete') or done['task']!=1:continue
        method=METHODS.get(cfg['classifier']['name'])
        if method is None:continue
        constraint=cfg['classifier']['kwargs'].get('update_constraint','none')
        if constraint!='none':method+='_'+constraint
        key=dict(depth=2*(cfg['backbone']['kwargs']['depth']+1),rank=cfg['tasks']['mnist']['rank'],
                 old_seed=cfg['seed'],new_seed=cfg['dln_new_seed'],method=method)
        if key['depth'] not in a.depths or key['rank'] not in a.ranks or method not in a.methods or key['new_seed'] not in a.new_seeds:continue
        identity=tuple(key.values());assert identity not in seen,'Duplicate trajectories: select one protocol';seen.add(identity)
        source_hash=manifest['sources'][cfg['dln_old_checkpoint']]
        old_key=tuple(key[k] for k in ['depth','rank','old_seed'])
        assert old_hashes.setdefault(old_key,source_hash)==source_hash,'Paired old checkpoints differ'
        learning_rates.append(float(cfg['optimizer']['kwargs']['inc_lr']))
        frame=pd.read_csv(folder/'variants.csv');frame=frame[~frame.condition.str.startswith('layer_')].assign(**key)
        layer=pd.read_csv(folder/'variant_geometry.csv');layer=layer[(layer.condition=='raw')&pd.to_numeric(layer.layer,errors='coerce').notna()].assign(**key)
        assert layer.groupby('step').layer.nunique().eq(key['depth']).all(),'Missing layer geometry'
        layer_mean=layer.groupby('step')[['erank_full','erank_principal','update_erank_principal']].mean().rename(columns={'erank_full':'mean_layer_erank_full','erank_principal':'mean_layer_erank_principal','update_erank_principal':'mean_layer_update_erank_principal'})
        frame=frame.join(layer_mean,on='step')
        frame.loc[frame.condition!='raw',list(layer_mean.columns)]=np.nan
        frames.append(frame);layers.append(layer)
        metrics=pd.read_csv(folder/'metrics.csv');last=metrics.sort_values('step').iloc[-1];first=metrics[metrics.step==1].iloc[0]
        traces.append(metrics[['step','alpha']].assign(**key))
        terminal=frame[frame.step==last.step]
        assert len(terminal)>0 and int(last.step)==int(done['steps'])
        assert np.isclose(terminal[terminal.condition=='raw'].iloc[0].alpha,last.alpha,rtol=1e-8)
        for row in terminal.to_dict('records'):
            row.update(initial_alpha=float(first.alpha),raw_alpha=float(last.alpha),steps=int(last.step),
                       alpha_over_initial=row['alpha']/first.alpha,
                       fraction_initial_drop_recovered=(row['alpha']-last.alpha)/(first.alpha-last.alpha) if first.alpha>last.alpha else None)
            endpoints.append(row)
        mode_path=folder/'negative_modes/modes.json'
        if mode_path.exists():
            eig=json.loads(mode_path.read_text());best=min(eig,key=lambda x:x['eigenvalue'])
            cluster=json.loads((folder/'negative_modes/negative_subspace.json').read_text())
            tail=metrics[metrics.step>=.75*last.step].alpha
            modes.append(dict(**key,steps=int(last.step),endpoint_alpha=float(last.alpha),mode_alpha=best['alpha'],
                mode_residual=best['relative_residual'],mode_projection_energy=best['endpoint_projection_energy'],
                cluster_alpha=cluster['alpha'],cluster_projection_energy=cluster['projection_energy'],
                endpoint_residual_to_minimum=cluster['endpoint_residual_to_minimum'],
                endpoint_new_rayleigh=cluster['endpoint_new_rayleigh'],minimum_eigenvalue=best['eigenvalue'],
                tail_relative_range=(tail.max()-tail.min())/max(abs(tail.mean()),1e-280)))
        sources.append(str(path))
    if not frames:raise ValueError('No complete native diagnostics')
    assert np.allclose(learning_rates,learning_rates[0]),'Do not pool different learning rates'
    data=pd.concat(frames,ignore_index=True);layer_data=pd.concat(layers,ignore_index=True);ends=pd.DataFrame(endpoints)
    assert not data.duplicated(KEYS+['step','condition']).any()
    raw=data[data.condition=='raw'].copy();raw['other_outside']=raw.outside_principal-raw.input_pn
    # Raw propagation efficiency also responds to non-PP energy. Isolate the
    # PP block before interpreting a change as internal principal mismatch.
    factors=['update_old_context_efficiency','update_propagation_coherence','optimal_propagated_energy_per_update_energy']
    pp=data[data.condition=='principal'][KEYS+['step']+factors].rename(columns={x:'PP_'+x for x in factors})
    raw=raw.merge(pp,on=KEYS+['step'],validate='one_to_one')
    coverage=raw[KEYS].drop_duplicates().groupby(['depth','rank','method']).size().rename('runs')
    grid=pd.MultiIndex.from_product([a.depths,a.ranks,a.methods],names=['depth','rank','method'])
    coverage=coverage.reindex(grid,fill_value=0);coverage.to_csv(a.output/'coverage.csv')
    partial=not coverage.eq(a.expected_pairs).all();prefix='PARTIAL: ' if partial else ''
    raw.to_csv(a.output/'measured_raw_geometry.csv',index=False);layer_data.to_csv(a.output/'per_layer_geometry.csv',index=False)
    ends.to_csv(a.output/'paired_endpoint_variants.csv',index=False)
    restoration_effects(ends,a.output,a.depths,a.ranks,prefix)
    depth_factor_pairs(ends).to_csv(a.output/'paired_depth_factors.csv',index=False)
    input_controls(data,a.output,a.depths,a.ranks,prefix,a.expected_pairs)
    alignment_trajectories(pd.concat(traces,ignore_index=True),a.output,a.depths,a.ranks,prefix)
    learning_comparison(raw,a.output,a.depths,a.ranks,prefix)
    colors=dict(COLORS,**{m:plt.get_cmap('tab10')(i+3) for i,m in enumerate(m for m in LABELS if m not in COLORS)})
    for metric,title in METRICS.items():
        fig,axes=panels(a.depths,a.ranks,prefix+title);handles={}
        for i,d in enumerate(a.depths):
            for j,r in enumerate(a.ranks):
                ax=axes[i,j];cell=raw[(raw.depth==d)&(raw['rank']==r)]
                for k,method in enumerate(a.methods):measured(ax,cell[cell.method==method],metric,LABELS[method],colors[method],handles,['o','s','^','v','D','x','+'][k])
                ax.set_xscale('log');ax.set_xlabel('measured new-task step')
        finish(fig,a.output/(metric+'_grid'),handles)
    for method in a.methods:
        sub=data[data.method==method]
        if sub.empty:continue
        conditions=['raw','principal','restore_principal'] if method=='gd' else ['raw','restore_principal'] if method=='principal' else ['raw','remove_input_pn','restore_after_input_pn','principal','restore_principal']
        names={'raw':'raw','principal':'PP only','remove_input_pn':'remove first PN','restore_after_input_pn':'remove PN + restore directions','restore_principal':'PP + restore directions'}
        fig,axes=panels(a.depths,a.ranks,prefix+LABELS[method]+': cumulative update variants');handles={}
        for i,d in enumerate(a.depths):
            for j,r in enumerate(a.ranks):
                ax=axes[i,j];cell=sub[(sub.depth==d)&(sub['rank']==r)]
                for k,c in enumerate(conditions):measured(ax,cell[cell.condition==c],'alpha',names[c],plt.get_cmap('tab10')(k),handles,['o','s','^','x','D'][k])
                ax.set_xscale('log');ax.set_xlabel('measured new-task step')
        finish(fig,a.output/(method+'_variants'),handles)
    if modes:
        points=pd.DataFrame(modes)
        mode_grid=pd.MultiIndex.from_product([a.depths,a.ranks,[m for m in a.methods if m.startswith('quadratic')]],
                                             names=['depth','rank','method'])
        mode_counts=points.groupby(['depth','rank','method']).size().reindex(mode_grid,fill_value=0)
        mode_counts.rename('runs').to_csv(a.output/'mode_coverage.csv')
        # Training completion does not imply that the later mode analysis has finished.
        mode_prefix=prefix or ('' if mode_counts.eq(a.expected_pairs).all() else 'PARTIAL: ')
        # This residual detects membership even when a degenerate eigenspace is
        # larger than the few computed eigenvectors. It is not an alpha error.
        points['minimum_residual_pass']=points.endpoint_residual_to_minimum<=1e-3
        points.to_csv(a.output/'mode_endpoint_pairs.csv',index=False)
        for x,title in [('mode_alpha','Most-negative mode'),('cluster_alpha','Projection onto resolved negative modes')]:
            fig,axes=panels(a.depths,a.ranks,mode_prefix+title+' vs Q endpoint');handles={}
            for i,d in enumerate(a.depths):
                for j,r in enumerate(a.ranks):
                    ax=axes[i,j];cell=points[(points.depth==d)&(points['rank']==r)].dropna(subset=[x])
                    for method,g in cell.groupby('method'):
                        handles[LABELS[method]]=ax.scatter(g[x],g.endpoint_alpha,c=[colors[method]],alpha=.75,s=32,label=LABELS[method])
                    failed=cell[~cell.minimum_residual_pass]
                    if len(failed):handles['endpoint residual > 1e-3']=ax.scatter(failed[x],failed.endpoint_alpha,facecolors='none',edgecolors='black',s=90)
                    if len(cell):
                        lo=min(0.,cell[x].min(),cell.endpoint_alpha.min());hi=max(0.,cell[x].max(),cell.endpoint_alpha.max())
                        span=max(hi-lo,1.);lo-=.04*span;hi+=.04*span
                        ax.set(xlim=(lo,hi),ylim=(lo,hi))
                        ax.ticklabel_format(style='plain',useOffset=False)
                        ax.xaxis.set_major_locator(plt.MaxNLocator(3));ax.yaxis.set_major_locator(plt.MaxNLocator(3))
                        ax.text(.5,.92,f'n = {len(cell)}',ha='center',transform=ax.transAxes)
                        line,=ax.plot([lo,hi],[lo,hi],c='black',ls='--');handles['equality']=line
                    ax.set_xlabel('Most-negative mode alpha' if x=='mode_alpha' else 'Resolved-subspace alpha')
            finish(fig,a.output/(x+'_endpoint_scatter'),handles)
    (a.output/'source.json').write_text(json.dumps(dict(sources=sources,new_seeds=a.new_seeds,runs=len(seen),expected_runs=len(grid)*a.expected_pairs,
        partial=partial,geometry='Only measured checkpoints; erank of old-PP block product differs from mean per-layer erank',
        dispersion='Descriptive std across paired old/new runs; not a confidence interval',
        mode_quality='All points retained; outline marks endpoint minimum-eigenvalue residual > 1e-3'),indent=2)+'\n')
    print(json.dumps(dict(runs=len(seen),expected=len(grid)*a.expected_pairs,partial=partial)))


if __name__=='__main__':main()
