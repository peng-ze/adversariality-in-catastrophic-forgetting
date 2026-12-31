"""Synthetic checks for each factor and the combined higher-order alignment.

Example: python scripts/analysis/validate_synthetic.py --widths 128 256 --output output/higher_orders_synthetic
"""
import argparse
import csv
import json
import time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from core.model.higher_orders import higher_order_estimate, measure_higher_order_alignment


def sample_grid(widths,depths,ranks,samples,device,seed,output,batch_size=8,p_max=12):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    all_rows=[]
    start=time.time()
    for d in widths:
        for L in depths:
            for r in ranks:
                diagonal=torch.zeros(d,device=device,dtype=torch.float32);diagonal[:r]=1
                target=torch.diag(diagonal)
                weights=[target.clone() for _ in range(L)]
                measured=measure_higher_order_alignment(weights,target,min(p_max,2*L),
                    new_task_samples=samples,trace_samples=samples,batch_size=batch_size,
                    seed=seed+1000*d+100*L+r)
                for p,values in measured.items():
                    theory=higher_order_estimate(p,L,d,r)
                    row=dict(d=d,L=L,r=r,p=p,seed=seed,**values)
                    for key in ('numerator','gaussian_trace','norm_moment','alignment'):
                        row['theory_'+key]=theory[key]
                        row['ratio_'+key]=values[key]/theory[key]
                    all_rows.append(row)
                with (output/'measurements.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
                    writer.writeheader();writer.writerows(all_rows)
                print(f'd={d} L={L} r={r}: '+str({p:round(v["alignment"]/higher_order_estimate(p,L,d,r)["alignment"],3) for p,v in measured.items()}),flush=True)
    (output/'run.json').write_text(json.dumps(dict(widths=widths,depths=depths,ranks=ranks,
        samples=samples,device=device,seed=seed,batch_size=batch_size,p_max=p_max,seconds=time.time()-start),indent=2))
    return all_rows


def plot_results(csv_paths,output):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frame=pd.concat([pd.read_csv(path) for path in csv_paths],ignore_index=True)
    error_label = 'SE across old training seeds (MC SE for a single seed)' if 'old_seed_count' in frame else 'MC standard error'
    frame['leading_alignment']=[higher_order_estimate(int(x.p),int(x.L),int(x.d),int(x.r))['leading_alignment']
                                 for x in frame.itertuples()]
    frame['ratio_leading_alignment']=frame.alignment/frame.leading_alignment
    frame['relative_error_alignment']=(frame.ratio_alignment-1).abs()
    frame['relative_error_leading_alignment']=(frame.ratio_leading_alignment-1).abs()
    frame.to_csv(output/'all_measurements.csv',index=False)
    slopes=[]
    names=['numerator','gaussian_trace','norm_moment','alignment']
    labels=['Actual-gradient form','Gaussian reference form','Gradient norm moment','Combined alignment']
    for (d,p),group in frame.groupby(['d','p']):
        fig,axes=plt.subplots(1,4,figsize=(17,4),layout='constrained')
        shown={group.L.min(),p//2,p//2+1,group.L.max()}
        for L,part in group.groupby('L'):
            part=part.sort_values('r')
            for ax,key,label in zip(axes,names,labels):
                if L not in shown:
                    continue
                line,=ax.loglog(part.r,part['theory_'+key],label=f'L={L} theory')
                ax.errorbar(part.r,part[key],yerr=part[key+'_se'],fmt='o',color=line.get_color(),capsize=2)
                if key=='alignment':
                    ax.loglog(part.r,part.leading_alignment,':',color=line.get_color(),alpha=.8,
                              label=f'L={L} rough leading')
                ax.set(xlabel='rank r',ylabel=label);ax.grid(alpha=.2,which='both')
            fit=lambda values: (np.polyfit(np.log(part.r),np.log(values),1)[0]
                                if part.r.nunique()>1 else float('nan'))
            slope=fit(part.alignment)
            expected=-(p//2-1) if p==2*L else -p//2
            slopes.append(dict(d=d,p=p,L=L,measured_slope=slope,
                full_estimate_slope=fit(part.theory_alignment),
                predicted_slope=expected))
        axes[-1].legend(fontsize=8)
        fig.suptitle(f'd={d}, p={p}; representative depths; points: measurements ± one {error_label}')
        fig.savefig(output/f'components_d{d}_p{p}.png',dpi=150)
        fig.savefig(output/f'components_d{d}_p{p}.pdf')
        plt.close(fig)
        # All depths remain visible here without a crowded legend of 19 curves.
        fig,ratio_axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for r,part in group.groupby('r'):
            part=part.sort_values('L')
            for ax,column,label in zip(ratio_axes,
                    ['ratio_alignment','ratio_leading_alignment'],['Full estimate','Leading only']):
                denominator=part.theory_alignment if column=='ratio_alignment' else part.leading_alignment
                ax.errorbar(part.L,part[column],yerr=part.alignment_se/denominator,
                            fmt='o-',label=f'r={r:g}',markersize=3,capsize=2)
                ax.set(xlabel='actual depth L',ylabel='Measured / estimate',title=label)
        for ax in ratio_axes:
            ax.axhline(1,color='black',linewidth=.8);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(f'd={d}, derivative order p={p}; all depths; bars: one {error_label}')
        fig.savefig(output/f'ratios_by_depth_d{d}_p{p}.png',dpi=150)
        fig.savefig(output/f'ratios_by_depth_d{d}_p{p}.pdf')
        plt.close(fig)
    pd.DataFrame(slopes).to_csv(output/'slopes.csv',index=False)
    ratios=frame.groupby(['d','p','L'])[['ratio_'+n for n in names]].agg(['min','median','max'])
    ratios.to_csv(output/'ratio_summary.csv')
    return frame


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--widths',nargs='+',type=int,default=[128,256])
    parser.add_argument('--depths',nargs='+',type=int,default=list(range(2,21)))
    parser.add_argument('--ranks',nargs='+',type=int,default=[1,2,4,8])
    parser.add_argument('--p-max',type=int,default=12)
    parser.add_argument('--samples',type=int,default=512)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--seed',type=int,default=20260915)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plot-only',nargs='+')
    args=parser.parse_args()
    if args.plot_only:
        plot_results(args.plot_only,args.output)
    else:
        sample_grid(args.widths,args.depths,args.ranks,args.samples,args.device,args.seed,args.output,args.batch_size,args.p_max)
        plot_results([args.output/'measurements.csv'],args.output)
