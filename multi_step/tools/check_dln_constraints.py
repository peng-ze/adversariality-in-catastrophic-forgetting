"""Check the real training hooks against dense constrained quadratic GD."""
import argparse,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.model.alignment_change import DLNFinetune,SecondOrderApproximatedLossLandscape
from core.model.dln_constraints import MODES,old_bases,project
from core.model.dln_graph import FrozenDLN,regression_loss


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(738)
    weights=[torch.diag(torch.tensor([1.1,.8,.03])) for _ in range(3)]
    bases=old_bases(weights);target=torch.randn(3,3);flat=torch.cat([w.flatten() for w in weights])
    unpack=lambda v:list(v.reshape(3,3,3).unbind())
    pack=lambda v:torch.cat([w.flatten() for w in v])
    loss=lambda v:regression_loss(unpack(v),target,.1)
    h=torch.autograd.functional.hessian(loss,flat)
    g=torch.autograd.functional.jacobian(loss,flat)
    graph=FrozenDLN(weights,target,.1);errors={}
    for mode in MODES:
        eye=torch.eye(flat.numel())
        p=torch.stack([pack(project(unpack(v),bases,mode)) for v in eye],dim=1)
        errors[mode+'_symmetric']=float((p-p.T).abs().max())
        errors[mode+'_idempotent']=float((p@p-p).abs().max())
        v=torch.randn_like(flat)
        errors[mode+'_projected_hvp']=float((pack(project(graph.hvp(project(unpack(v),bases,mode)),bases,mode))-p@h@p@v).abs().max())
        for delay in [0,3]:
            model=SecondOrderApproximatedLossLandscape.__new__(SecondOrderApproximatedLossLandscape)
            torch.nn.Module.__init__(model)
            params=torch.nn.ParameterList([torch.nn.Parameter(w.clone()) for w in weights])
            model.weights=params;model.get_weights=lambda task_idx:params
            model.task_idx=1;model.update_constraint=mode;model.constraint_start_step=delay
            model._constraint_updates=0;model.constraint_bases=bases;model.stable_quadratic=True
            model.new_task_initial_weights=weights;model.normalized_delta=[torch.zeros_like(w) for w in weights]
            model.quadratic_step_lr=.04;model.quadratic_forcing_scale=1.;model.quadratic_log_scale=0.
            exact=torch.zeros_like(flat)
            for step in range(1,16):
                delta=pack(model.normalized_delta)
                model._stable_gradient=unpack(model.quadratic_forcing_scale*g+h@delta)
                for w in params:w.update=torch.full_like(w,99.)
                model.after_update();model.after_step()
                gradient=g+h@exact
                exact-=.04*(p@gradient if step>delay else gradient)
                error=float((pack(model.normalized_delta)/model.quadratic_forcing_scale-exact).abs().max())
                errors[f'{mode}_delay{delay}_step{step}']=error
                if step==8:
                    # Equivalent normalized representation must leave physical dynamics unchanged.
                    for d in model.normalized_delta:d.div_(100.)
                    model.quadratic_forcing_scale/=100.
                    model.quadratic_log_scale+=float(torch.tensor(100.).log())
            gd=DLNFinetune.__new__(DLNFinetune);torch.nn.Module.__init__(gd)
            gd.get_weights=lambda task_idx:params;gd.task_idx=1;gd.update_constraint=mode
            gd.constraint_start_step=delay;gd._constraint_updates=0;gd.constraint_bases=bases
            for step in range(1,6):
                proposed=torch.randn_like(flat)
                for w,update in zip(params,unpack(proposed)):w.update=update.clone()
                gd.after_update()
                expected=p@proposed if step>delay else proposed
                errors[f'{mode}_gd_delay{delay}_step{step}']=float((pack([w.update for w in params])-expected).abs().max())
    assert max(errors.values())<1e-9,errors
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(passed=True,checks=len(errors),maximum_error=max(errors.values()),errors=errors),indent=2)+'\n')
    print('PASS',len(errors),'checks; maximum error',max(errors.values()))


if __name__=='__main__':main()
