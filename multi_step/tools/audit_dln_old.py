"""Audit the original-directory old-model grid against the fixed paper protocol."""
import argparse,json,hashlib,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.dln_variants import erank,propagation_efficiency


def weight_geometry(weights,product):
    """Optional baseline geometry, using the same definitions as new-task diagnostics."""
    spectra=[];principal_eranks=[];previous_u=None;pp_product=None
    for w in weights:
        u,s,vh=torch.linalg.svd(w,full_matrices=False)
        k=int((s.square().cumsum(0)<.95*s.square().sum()).sum())+1
        spectra.append(s);principal_eranks.append(erank(s[:k]))
        core=torch.diag(s[:k])
        pp_product=core if previous_u is None else core@(vh[:k]@previous_u)@pp_product
        pp_product/=pp_product.abs().max().clamp_min(1e-280)
        previous_u=u[:,:k]
    return dict(weight_propagation_efficiency=propagation_efficiency(weights,spectra),
                mean_layer_erank_full=sum(erank(s) for s in spectra)/len(weights),
                mean_layer_erank_principal=sum(principal_eranks)/len(weights),
                weight_product_erank_full=erank(torch.linalg.svdvals(product)),
                weight_product_erank_principal=erank(torch.linalg.svdvals(pp_product)))


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',action='store_true',help='Also measure automatic alignment and all four weight erank scopes')
    a=p.parse_args()
    torch.set_num_threads(1);records=[];missing=[];errors=[]
    for depth in [4,6,8,10]:
        for rank in [2,4,6,8,10]:
            for seed in range(1,6):
                case=f'D{depth}_r{rank}_s{seed}';directory=a.root/case
                if not (directory/'done.json').exists():missing.append(case);continue
                try:
                    done=json.loads((directory/'done.json').read_text());manifest=json.loads((directory/'run_manifest.json').read_text())
                    cfg=manifest['parameters'];saved=torch.load(directory/'checkpoint.pt',weights_only=False,map_location='cpu')
                    block_depth=depth//2-1;lr=.1*min(5,rank/2*(1+max(0,5-block_depth)))
                    assert done['complete'] and done['task']==0 and done['steps']==23600
                    assert saved['old_epochs']==cfg['init_epoch']==200 and saved['old_steps']==23600
                    assert saved['seed']==cfg['seed']==seed and cfg['tasks']['mnist']['rank']==rank
                    assert cfg['tasks']['mnist']['batch_size']==512 and cfg['backbone']['kwargs']['depth']==block_depth
                    opt=cfg['optimizer'];assert opt['name']=='SGD' and opt['kwargs']['init_weight_decay']==.001 and opt['kwargs']['momentum']==0
                    assert abs(opt['kwargs']['lr']-lr)<1e-7
                    assert len(saved['weights'])==depth and all(w.shape==(784,784) for w in saved['weights'])
                    assert all(bool(torch.isfinite(w).all()) for w in saved['weights'])
                    product=saved['weights'][0].double()
                    for weight in saved['weights'][1:]:product=weight.double()@product
                    target=saved['phi'].double()
                    relative=float((product-target).square().sum()/target.square().sum())
                    with (directory/'checkpoint.pt').open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
                    record=dict(case=case,depth=depth,rank=rank,seed=seed,epochs=200,steps=23600,lr=lr,weight_decay=.001,
                                        relative_matrix_mse=relative,checkpoint_sha256=digest,sources=manifest['sources'])
                    if a.geometry:
                        record.update(weight_geometry([w.double() for w in saved['weights']],product))
                    records.append(record)
                except Exception as exc:errors.append(dict(case=case,error=repr(exc)))
    result=dict(expected=100,complete=len(records),missing=missing,errors=errors,all_complete=len(records)==100 and not errors,records=records)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ['expected','complete','all_complete','errors']},indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
