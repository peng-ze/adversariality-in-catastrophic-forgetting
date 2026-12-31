"""Independent checks against dense derivatives and the original higher-order class."""
import argparse,json,sys,math
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.hessian import HigherOrderDerivatives
from core.model.dln_graph import FrozenDLN,regression_loss,directional_loss_coefficients
from analyze_dln_paper import density


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1);torch.manual_seed(421)
    weights=[torch.randn(3,3)*.4 for _ in range(3)];target=torch.randn(3,3);direction=[torch.randn_like(x)*.1 for x in weights]
    coefficient=.3;loss=lambda w:regression_loss(w,target,coefficient)
    polynomial=directional_loss_coefficients(weights,target,direction,coefficient)
    original=HigherOrderDerivatives(weights,loss).compute(direction,6,include_factorial=True)
    errors={f'original_order_{i}':abs(float(x)-float(y[0])) for i,(x,y) in enumerate(zip(polynomial,original))}
    errors['full_taylor']=abs(float(polynomial.sum())-float(loss([x+y for x,y in zip(weights,direction)])))
    batched=[torch.stack([x,-x]) for x in direction]
    batch=directional_loss_coefficients(weights,target,batched,coefficient)
    errors['batched']=float((batch[0]-polynomial).abs().max())
    errors['odd_isotropic_cancellation']=float(batch[:,1::2].mean(0).abs().max())
    assert float(batch[:,1].abs().mean())>0
    for maximum in [1,2,4]:
        value=directional_loss_coefficients(weights,target,direction,coefficient,maximum)
        errors[f'truncated_{maximum}']=float((value-polynomial[:maximum+1]).abs().max())
    # Independent binomial formula covers D4's full degree and D10's first ten orders.
    for depth,maximum in [(4,8),(10,10)]:
        w=[torch.tensor([[.8]]) for _ in range(depth)];v=[torch.tensor([[.2]]) for _ in w]
        terms=directional_loss_coefficients(w,torch.zeros(1,1),v,coefficient,maximum)
        expected=torch.tensor([.5*coefficient*math.comb(2*depth,k)*.8**(2*depth-k)*.2**k for k in range(maximum+1)])
        errors[f'depth_{depth}_binomial']=float((terms-expected).abs().max())
    graph=FrozenDLN(weights,target,coefficient)
    flat=torch.cat([w.flatten() for w in weights]);unpack=lambda x:list(x.reshape(3,3,3).unbind())
    h=torch.autograd.functional.hessian(lambda x:loss(unpack(x)),flat)
    v=torch.randn_like(flat);v/=v.norm();eigen,mass=density(graph,unpack(v),20)
    exact=float(v@h@v);observed=float(eigen@mass)
    cdf=dict(probability_error=abs(float(mass.sum())-1),first_moment_relative_error=abs(exact-observed)/abs(exact),
             second_moment_relative_error=abs(float((eigen**2)@mass)-float(v@h@h@v))/abs(float(v@h@h@v)))
    assert max(errors.values())<1e-10,errors
    assert max(cdf.values())<1e-4,cdf
    out=dict(passed=True,polynomial_errors=errors,cdf_errors=cdf,cdf_tolerance=1e-4,
             cdf_note='Original Lanczos normalization uses epsilon 1e-6; moment error explicitly checked.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(out)


if __name__=='__main__':main()
