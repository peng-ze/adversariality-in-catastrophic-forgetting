"""Paper DLN diagnostics from a native run; this tool never launches training.

Uses original bound formulas and Lanczos density, and finite-polynomial higher
contractions independently checked against original HigherOrderDerivatives.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.model.dln_graph import FrozenDLN,directional_loss_coefficients
from core.hessian import MyHessian,HigherOrderStatistics


def norm2(vector):return sum(x.square().sum() for x in vector)


class BoundLog:
    def __init__(self):self.values={}
    def log_metrics(self,values,prefix=None,**kwargs):
        self.values.update({f'{prefix}/{key}':float(value) for key,value in values.items()})


def density(graph,vector,steps):
    # Adapt the original density routine to the shared, sample-free graph HVP.
    # Scaling makes its fixed numerical epsilon negligible for tiny MSE curvature.
    scale=sum(w.numel() for w in graph.weights)/float(graph.trace())
    solver=MyHessian.__new__(MyHessian)
    solver.params=graph.weights;solver.device=graph.target.device
    solver.model=torch.nn.ParameterList(graph.weights);solver.full_dataset=True
    solver.dataloader_hv_product=lambda v:(None,[h*scale for h in graph.hvp(v)])
    eigen,mass=solver.density(iter=steps,n_v=1,v=vector)
    return np.asarray(eigen[0])/scale,np.asarray(mass[0])


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--old-output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--trace-probes',type=int,default=400);p.add_argument('--trace-batch',type=int,default=4)
    p.add_argument('--p-max',type=int,default=10);p.add_argument('--cdf-probes',type=int,default=8);p.add_argument('--cdf-steps',type=int,default=150)
    p.add_argument('--sections',nargs='+',choices=['bounds','higher','cdf'],default=['bounds','higher','cdf'])
    p.add_argument('--skip-completed',action='store_true')
    a=p.parse_args();torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32=False
    initial=torch.load(a.run/'initial.pt',weights_only=False)
    weights=[w.to(a.device).double() for w in initial['weights']];target=initial['old_target'].to(a.device).double()
    graph=FrozenDLN(weights,target,initial['coefficient']);dimension=sum(w.numel() for w in weights)
    a.output.mkdir(parents=True,exist_ok=True);a.old_output.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256()
    for value in initial['weights']+[initial['old_target']]:signature.update(value.contiguous().numpy().tobytes())
    protocol=dict(old_hash=signature.hexdigest(),coefficient=initial['coefficient'],trace_probes=a.trace_probes,p_max=min(a.p_max,2*len(weights)),dtype='float64',random_seed=513001)
    meta=a.old_output/'protocol.json'
    if meta.exists():assert json.loads(meta.read_text())==protocol,'Different old model or probe protocol'
    else:meta.write_text(json.dumps(protocol,indent=2)+'\n')
    # Queue recovery may revisit finished analyses. Reuse only the same source
    # and numerical protocol; changed inputs still go through normal analysis.
    completion=a.output/'done.json'
    if a.skip_completed and completion.exists():
        previous=json.loads(completion.read_text())
        required={'bounds':[a.old_output/'bounds.json'],
                  'higher':[a.output/'higher_order_alignment.csv',a.old_output/'trace_check.json'],
                  'cdf':[a.output/'hessian_cdf.csv',a.output/'cdf_check.json']}
        cdf_meta=a.old_output/'cdf_protocol.json'
        cdf_matches=('cdf' not in a.sections or (cdf_meta.exists() and
            json.loads(cdf_meta.read_text())==dict(old_hash=protocol['old_hash'],
                steps=a.cdf_steps,probes=a.cdf_probes,seed=625001)))
        inputs=[a.run/'initial.pt',a.run/'snapshots/step_1.pt',a.run/'run_manifest.json']
        if (previous.get('run')==str(a.run) and previous.get('old_output')==str(a.old_output)
                and previous.get('protocol')==protocol
                and cdf_matches
                and all(path.stat().st_mtime_ns<=completion.stat().st_mtime_ns for path in inputs)
                and set(a.sections)<=set(previous.get('sections',[]))
                and all(path.exists() for section in a.sections for path in required[section])):
            print(f'Skipping completed paper analysis with matching protocol: {a.output}')
            return
    if 'bounds' in a.sections and not (a.old_output/'bounds.json').exists():
        logger=BoundLog()
        raw=HigherOrderStatistics.log_target_agnostic_part(None,logger,weights)
        bounds=dict(full_parameter_dimension=dimension,old_trace=float(graph.trace()),
                    bounds={key:dimension*float(value) for key,value in raw.items()},diagnostics=logger.values,
                    assumptions='Original balanced/exact-fit bound formulas; record deviations before claiming a rigorous bound for trained weights.')
        (a.old_output/'bounds.json').write_text(json.dumps(bounds,indent=2)+'\n')
    if 'higher' in a.sections:
        probe_path=a.old_output/'higher_order_probe_terms.pt'
        if probe_path.exists():samples=torch.load(probe_path,weights_only=False)
        else:
            generator=torch.Generator(device=a.device).manual_seed(protocol['random_seed']);batches=[]
            for offset in range(0,a.trace_probes,a.trace_batch):
                n=min(a.trace_batch,a.trace_probes-offset)
                v=[torch.randn((n,*w.shape),device=a.device,generator=generator) for w in weights]
                energy=sum(x.square().sum((-2,-1)) for x in v)
                v=[x/energy.sqrt()[:,None,None] for x in v]
                batches.append(directional_loss_coefficients(weights,target,v,initial['coefficient'],protocol['p_max']).cpu())
            samples=torch.cat(batches);torch.save(samples,probe_path)
        rows=[]
        for order in range(1,samples.shape[1]):
            x=samples[:,order]
            rows.append(dict(order=order,probes=len(x),signed_mean=float(x.mean()),signed_standard_error=float(x.std()/len(x)**.5),
                             absolute_mean=float(x.abs().mean()),absolute_standard_error=float(x.abs().std()/len(x)**.5)))
        pd.DataFrame(rows).to_csv(a.old_output/'generalized_traces.csv',index=False)
        direction=torch.load(a.run/'snapshots/step_1.pt',weights_only=False)['direction']
        direction=[x.to(a.device) for x in direction];size=float(norm2(direction).sqrt())
        terms=directional_loss_coefficients(weights,target,direction,initial['coefficient'],protocol['p_max'])
        forms=[]
        for row in rows:
            order=row['order'];denominator=row['absolute_mean']*size**order
            # Odd signed isotropic moments vanish; abs(E[T]) is not E[abs(T)].
            forms.append(dict(order=order,term=float(terms[order]),absolute_alignment=abs(float(terms[order]))/denominator if denominator else None,
                              signed_isotropic_term=row['signed_mean']*size**order,absolute_isotropic_term=denominator))
        pd.DataFrame(forms).to_csv(a.output/'higher_order_alignment.csv',index=False)
        exact=float(graph.trace())/(2*dimension)
        (a.old_output/'trace_check.json').write_text(json.dumps(dict(exact_second=exact,estimated_second=rows[1]['signed_mean'],standard_error=rows[1]['signed_standard_error']),indent=2)+'\n')
    if 'cdf' in a.sections:
        direction=[x.to(a.device) for x in torch.load(a.run/'snapshots/step_1.pt',weights_only=False)['direction']]
        def sample(vector,kind,probe):
            vector=[x/norm2(vector).sqrt() for x in vector]
            eigen,mass=density(graph,vector,a.cdf_steps)
            hv=graph.hvp(vector);exact=float(sum((v*h).sum() for v,h in zip(vector,hv)))
            observed=float(eigen@mass)
            check=dict(kind=kind,probe=probe,mass_sum=float(mass.sum()),exact_rayleigh=exact,lanczos_first_moment=observed,
                       relative_moment_error=abs(observed-exact)/max(abs(exact),1e-280))
            if abs(check['mass_sum']-1)>1e-6 or check['relative_moment_error']>1e-3:
                raise ValueError(f'Original Lanczos failed its moment audit: {check}')
            return [dict(kind=kind,probe=probe,eigenvalue=float(e),weight=float(m)) for e,m in zip(eigen,mass)],check
        rows,first_check=sample(direction,'new_update',-1)
        checks=[first_check]
        # Isotropic old-Hessian probes are shared across all new tasks.
        cdf_protocol=dict(old_hash=protocol['old_hash'],steps=a.cdf_steps,probes=a.cdf_probes,seed=625001)
        cdf_meta=a.old_output/'cdf_protocol.json';cdf_cache=a.old_output/'isotropic_cdf.csv'
        if cdf_meta.exists():assert json.loads(cdf_meta.read_text())==cdf_protocol,'Different CDF probe protocol'
        if cdf_meta.exists() and cdf_cache.exists():
            rows.extend(pd.read_csv(cdf_cache).to_dict('records'))
            checks.extend(json.loads((a.old_output/'isotropic_cdf_check.json').read_text()))
        else:
            generator=torch.Generator(device=a.device).manual_seed(cdf_protocol['seed']);random_rows=[];random_checks=[]
            for probe in range(a.cdf_probes):
                vector=[torch.randn(w.shape,device=a.device,generator=generator) for w in weights]
                points,check=sample(vector,'isotropic',probe);random_rows.extend(points);random_checks.append(check)
            pd.DataFrame(random_rows).to_csv(cdf_cache,index=False)
            (a.old_output/'isotropic_cdf_check.json').write_text(json.dumps(random_checks,indent=2)+'\n')
            cdf_meta.write_text(json.dumps(cdf_protocol,indent=2)+'\n')
            rows.extend(random_rows);checks.extend(random_checks)
        pd.DataFrame(rows).to_csv(a.output/'hessian_cdf.csv',index=False)
        (a.output/'cdf_check.json').write_text(json.dumps(checks,indent=2)+'\n')
    (a.output/'done.json').write_text(json.dumps(dict(run=str(a.run),old_output=str(a.old_output),sections=a.sections,protocol=protocol),indent=2)+'\n')


if __name__=='__main__':main()
