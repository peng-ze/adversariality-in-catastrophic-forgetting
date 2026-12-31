"""Recompute all variant diagnostics from saved updates without retraining."""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.dln_experiment import DLNExperiment,svd
from core.dln_variants import VariantDiagnostics,variants
from core.model.dln_graph import FrozenDLN


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--endpoint-only',action='store_true')
    p.add_argument('--propagation-only',action='store_true',help='Fast supplement for older diagnostic tables')
    args=p.parse_args();torch.set_num_threads(1)
    initial=torch.load(args.run/'initial.pt',weights_only=False)
    obs=DLNExperiment(args.output,1)
    obs.w0=[w.to(args.device).double() for w in initial['weights']]
    obs.old_target=initial['old_target'].to(args.device).double()
    obs.new_target=initial['new_target'].to(args.device).double()
    obs.coefficient=initial['coefficient'];obs.dimension=initial['dimension'];obs.trace=initial['trace']
    obs.target_components={k:v.to(args.device).double() for k,v in initial.get('target_components',{}).items()}
    obs.old=FrozenDLN(obs.w0,obs.old_target,obs.coefficient);obs.bases=[]
    for w in obs.w0:
        u,s,vh=svd(w,full_matrices=False)
        k=int((s.square().cumsum(0)<.95*s.square().sum()).sum())+1
        obs.bases.append((u,vh.mT,k))
    obs.variant_diagnostics=VariantDiagnostics(obs)
    paths=[] if args.endpoint_only else sorted((args.run/'snapshots').glob('step_*.pt'),key=lambda x:int(x.stem.split('_')[-1]))
    if not paths:paths=[args.run/'endpoint.pt']
    sources={}
    for path in [args.run/'initial.pt']+paths:
        with path.open('rb') as handle:sources[str(path)]=hashlib.file_digest(handle,'sha256').hexdigest()
    propagation_rows=[]
    for path in paths:
        saved=torch.load(path,weights_only=False)
        log_scale=float(saved.get('log_scale',0.))
        old_scale=float(saved.get('old_scale',math.exp(-log_scale)))
        # Older archives only preserve the endpoint; never invent intermediate states.
        step=saved.get('step','endpoint')
        if args.propagation_only:
            for condition,vector,_ in variants([x.to(args.device).double() for x in saved['direction']],obs.bases):
                propagation_rows.append(dict(step=step,condition=condition,**obs.variant_diagnostics.propagation_factors(vector)))
            continue
        obs.record_variants(step,[x.to(args.device).double() for x in saved['direction']],log_scale,old_scale)
        obs.flush();print('Measured',path,flush=True)
    if propagation_rows:
        with (args.output/'propagation.csv').open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(propagation_rows[0]));writer.writeheader();writer.writerows(propagation_rows)
    (args.output/'analysis_manifest.json').write_text(json.dumps(dict(diagnostic_schema=2,sources=sources,
        old_term_underflow_possible=True,retraining=False),indent=2)+'\n')


if __name__=='__main__':main()
