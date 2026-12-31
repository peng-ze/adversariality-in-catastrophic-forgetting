"""Independent small CPU checks for diagnostic geometry and the delayed hook."""
import argparse,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.dln_experiment import DLNExperiment,svd,norm2
from core.dln_variants import VariantDiagnostics,variants,blocks,propagation_efficiency
from core.model.dln_graph import FrozenDLN,regression_loss,product
from core.model.alignment_change import PrincipalSpaceOnly
from core.data.dln_target import add_nonprincipal_target


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(711)
    errors={};w=[torch.diag(torch.tensor([3.,2.,.1,.03])) for _ in range(3)]
    obs=DLNExperiment(tempfile.mkdtemp(prefix='dln_diagnostics_'),3)
    obs.w0=w;obs.old_target=torch.randn(4,4);obs.new_target=torch.randn(4,4);obs.coefficient=.2
    obs.old=FrozenDLN(w,obs.old_target,.2);obs.trace=float(obs.old.trace());obs.dimension=48;obs.bases=[]
    for x in w:
        u,s,vh=svd(x,full_matrices=False);obs.bases.append((u,vh.mT,2))
    obs.variant_diagnostics=VariantDiagnostics(obs)
    d=[torch.randn_like(x)*.1 for x in w];energy=norm2(d)
    flat=torch.cat([x.flatten() for x in w]);direction=torch.cat([x.flatten() for x in d])
    unpack=lambda x:list(x.reshape(3,4,4).unbind())
    hessian=torch.autograd.functional.hessian(lambda x:regression_loss(unpack(x),obs.old_target,.2),flat)
    jacobian=torch.autograd.functional.jacobian(lambda x:product(unpack(x)).flatten(),flat)
    for name,vector,error in variants(d,obs.bases):
        row,layers,pairs=obs.variant_diagnostics.measure(1,name,vector,energy)
        v=torch.cat([x.flatten() for x in vector])
        direct=48*(v@hessian@v)/(hessian.trace()*(v@v))
        gn=48*.2*(jacobian@v).square().sum()/(hessian.trace()*(v@v))
        errors[name+'_alpha_dense']=abs(row['alpha']-float(direct))
        errors[name+'_gauss_newton_dense']=abs(row['alpha_gauss_newton']-float(gn))
        factored = (48*.2/obs.trace * row['optimal_propagated_energy_per_update_energy'] *
                    row['update_old_context_efficiency'] * row['update_propagation_coherence'])
        errors[name+'_propagation_factorization']=abs(factored-float(gn))
        errors[name+'_spectrum']=error
        errors[name+'_energy_closure']=abs(sum(row[k] for k in ['PP','PN','NP','NN'])-1)
        physical=[x+y for x,y in zip(w,vector)]
        errors[name+'_physical_log_loss']=abs(row['log_new_loss']-float(regression_loss(physical,obs.new_target,.2).log()))
        scaled=[x/20 for x in vector]
        other,_,_=obs.variant_diagnostics.measure(1,name,scaled,energy/400,float(torch.tensor(20.).log()),1/20)
        for key in ['alpha','weight_product_erank_full','weight_block_diagonal_erank_full','weight_propagation_efficiency','log_new_loss','log_update_energy']:
            errors[name+'_scale_'+key]=abs(row[key]-other[key])
        if name=='remove_boundary_half':
            errors['removed_input_pn']=float(blocks(vector[0],obs.bases[0])[1].norm())
            errors['removed_output_np']=float(blocks(vector[-1],obs.bases[-1])[2].norm())
    errors['aligned_propagation']=abs(propagation_efficiency(w)-1)
    # Exercise the actual optimizer hook with a known full-rank proposed update.
    params=[torch.nn.Parameter(x.clone()) for x in w]
    model=SimpleNamespace(threshold=.95,task_idx=1,_cached_task_idx=1,_principal_updates=0,principal_start_step=3)
    model._cached_gradient_projectors=PrincipalSpaceOnly._compute_gradient_projectors(model,params)
    model.get_weights=lambda task_idx:params
    model.remove_non_principal_parts_=lambda task_idx,weights:PrincipalSpaceOnly.remove_non_principal_parts_(model,task_idx,weights)
    for step in range(1,6):
        proposed=[torch.randn_like(x) for x in params]
        for x,g in zip(params,proposed):x.update=g.clone()
        PrincipalSpaceOnly.after_update(model)
        if step<=3:assert all(torch.equal(x.update,g) for x,g in zip(params,proposed))
        else:
            for x,g in zip(params,proposed):
                left,right=model._cached_gradient_projectors[x]
                errors[f'switch_{step}_{id(x)}']=float((x.update-left@g@right).norm())
    old=torch.diag(torch.tensor([3.,2.,0.,0.,0.,0.,0.,0.]));primary=2*old
    target,nn=add_nonprincipal_target(old,primary,2,2,4,.1,991)
    _,nn2=add_nonprincipal_target(old,primary,2,2,2,.1,991)
    errors['nn_output_orthogonality']=float(nn[:2].norm())
    errors['nn_input_orthogonality']=float(nn[:,:2].norm())
    errors['nn_equal_spectrum']=float((torch.linalg.svdvals(nn)[:4]-.3).abs().max())
    errors['nn_nested_rank']=float(((nn*nn2).sum()-nn2.square().sum()).abs())
    assert max(errors.values())<1e-9,errors
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(passed=True,checks=len(errors),maximum_error=max(errors.values()),errors=errors),indent=2)+'\n')
    print('PASS',len(errors),'checks; maximum error',max(errors.values()))


if __name__=='__main__':main()
