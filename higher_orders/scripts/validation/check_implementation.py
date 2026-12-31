"""Deterministic checks against autograd; run from the repository root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import math
import torch
from torch import nn
from core.model.higher_orders import higher_order_estimate, random_task_gradients, measure_higher_order_alignment
from core.model.dln_graph import directional_loss_coefficients,product,regression_loss
from core.hessian import HigherOrderDerivatives
from core.model.backbone.mixer import MLPMixer_backbone
from core.model.backbone.skip_connections import IdentitySkipConnection,BinomialArgs,DepthContributionArgs

torch.set_num_threads(2)
torch.manual_seed(175)
for depth in (0,.5,1,1.5,2):
 m=MLPMixer_backbone(image_size=4,channels=1,patch_size=4,dim=16,depth=depth,
   no_patch_mixer=True,make_activation=nn.Identity,make_normalization=nn.Identity,
   make_skip_connection=IdentitySkipConnection,without_bias=True,
   binomial_args=BinomialArgs(False,.1,None,False),skip_connection_args=DepthContributionArgs(1.,1.))
 assert sum(isinstance(x,nn.Linear) for x in m.modules())+1==2*depth+2
 assert m(torch.randn(3,1,4,4)).shape==(3,16)
 assert m.physical_depth(depth)==int(2*depth+2)
print('Half-integer depths: pass')
for L in (2,3,4):
 weights=[torch.randn(3,3,dtype=torch.double)/3 for _ in range(L)]
 target=torch.randn(3,3,dtype=torch.double)
 delta=[torch.randn_like(w) for w in weights]
 direct=HigherOrderDerivatives(weights,lambda ws:regression_loss(ws,target,.7)).compute(delta,2*L,True)
 fast=directional_loss_coefficients(weights,target,delta,.7)
 assert torch.allclose(fast,torch.tensor([float(v) for v in direct],dtype=torch.double),rtol=1e-9,atol=1e-9)
 # A first-layer gradient uniquely determines its sampled target for invertible suffix.
 gen=torch.Generator().manual_seed(731)
 gradients=random_task_gradients(weights,target,4,gen,.7)
 suffix=product(weights[1:])
 for i in range(4):
  sampled_target=product(weights)-torch.linalg.solve(suffix.T,gradients[0][i]/.7)
  assert torch.allclose(sampled_target@sampled_target.T,target@target.T,rtol=1e-8,atol=1e-9)
  ws=[w.clone().requires_grad_() for w in weights]
  check=torch.autograd.grad(regression_loss(ws,sampled_target,.7),ws)
  for a,g in zip(check,gradients):assert torch.allclose(a,g[i],rtol=1e-8,atol=1e-9)
  # Literal full-dataset MSE agrees with the whitened matrix-loss gradient.
  x=torch.eye(3,dtype=torch.double).repeat(1,3)*math.sqrt(3.15)
  full_loss=((product(ws)@x-sampled_target@x)**2).mean()
  check=torch.autograd.grad(full_loss,ws)
  for a,g in zip(check,gradients):assert torch.allclose(a,g[i],rtol=1e-8,atol=1e-9)
 for p in range(2,2*L+1,2):
  unit=higher_order_estimate(p,L,128,2)
  scaled=higher_order_estimate(p,L,128,2,.7,.3,.2)
  assert scaled['alignment']==unit['alignment']
  assert math.isclose(scaled['alignment'],scaled['numerator']/(scaled['sphere_trace']*scaled['norm_moment']),rel_tol=1e-12)
print('Polynomial/autograd, Haar-task gradients, and scale cancellation: pass')

# Supplying a fixed direction must recover its direct derivative form and norm.
weights=[torch.eye(3,dtype=torch.double) for _ in range(3)]
target=torch.eye(3,dtype=torch.double)
delta=[torch.randn_like(w) for w in weights]
measured=measure_higher_order_alignment(weights,target,6,updates=delta,trace_samples=4,seed=2)
coefficients=directional_loss_coefficients(weights,target,delta)
for p,value in measured.items():
 assert math.isclose(value['numerator'],float(coefficients[p])*math.factorial(p),rel_tol=1e-12)
 assert math.isclose(value['norm_moment'],sum(float(x.square().sum()) for x in delta)**(p/2),rel_tol=1e-12)
 estimate=higher_order_estimate(p,3,128,2,.7,.3,.2)
 assert math.isclose(estimate['numerator'],estimate['A']*sum(estimate[f'c{i}']*2**i for i in (1,2,3)),rel_tol=1e-12)
print('Fixed-displacement measurements and coefficient API: pass')

from core.data.prepared_mnist import PreparedWhitener
phi=torch.diag(torch.tensor([3.,4.,0.],dtype=torch.double))
flat=PreparedWhitener(phi,2.,uniform_spectrum=True)
assert torch.allclose(torch.linalg.svdvals(flat.weight),torch.tensor([12.5**.5,12.5**.5,0.],dtype=torch.double))
assert torch.allclose(flat.weight.norm(),phi.norm())
assert torch.equal(PreparedWhitener(phi,2.).weight,phi)
batch={'image':torch.randn(2,1,3,dtype=torch.double)}
images=batch['image'].clone()
assert torch.allclose(flat(batch)['regression'],images.flatten(1)@flat.weight.T)
print('Optional target whitening: rank, norm, labels, and unchanged default pass')

# Changing the trained spectrum must not change normalized theoretical alignment.
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO
from core.model.higher_orders import HigherOrderAlignmentRecordedFinetune
from scripts.analysis.summarize_runs import configured_rank_predictions, average_seeds
for spectrum in ([1.,1.,0.],[3.,.2,0.]):
 model=HigherOrderAlignmentRecordedFinetune.__new__(HigherOrderAlignmentRecordedFinetune)
 nn.Module.__init__(model)
 records=[]
 settings=dict(_reference_weights=[torch.diag(torch.tensor(spectrum,dtype=torch.double))]*2,
   _reference_phi=torch.diag(torch.tensor([1.,1.,0.],dtype=torch.double)),
   _reference_loader=SimpleNamespace(task_config=SimpleNamespace(rank=2),whitener=None),
   average_new_tasks=True,use_data_subset=False,trace_absolute=False,
   p_max=4,new_task_samples=8,trace_max_steps=8,trace_batch_size=4,
   _reference_loss_scale=.5,higher_order_seed=13,frozen_head=False,theory_rank=None,
   trace_include_factorial=False,task_idx=1,
   measurement_dir=None,_reference_task_idx=0,
   _experiment=SimpleNamespace(log_metrics=lambda metrics,**kwargs:records.append(metrics)))
 for name,value in settings.items():setattr(model,name,value)
 with redirect_stdout(StringIO()):model._print_higher_order_statistics()
 assert records[0]['rank']==2
 for p in (2,4):
  assert records[0][f'order_{p}_estimated_alignment']==higher_order_estimate(p,2,3,2)['alignment']

# Repair old effective-rank predictions without changing measured quantities.
for old_rank in (1.4,2.7):
 previous=higher_order_estimate(4,3,128,old_rank,1.3,.7)
 values=dict(rank=old_rank,sigma=1.3,width=128)
 for key in ('numerator','gaussian_trace','norm_moment'):
  values[f'order_4_estimated_{key}']=previous[key]/(1 if key=='norm_moment' else math.factorial(4))
 sigma,prediction=configured_rank_predictions(4,3,2,values)
 expected=higher_order_estimate(4,3,128,2,sigma,.7)
 assert prediction['alignment']==higher_order_estimate(4,3,128,2)['alignment']
 for key in ('numerator','gaussian_trace','norm_moment'):
  assert math.isclose(prediction[key],expected[key]/(1 if key=='norm_moment' else math.factorial(4)),rel_tol=1e-12)
print('Configured-rank theory is spectrum/seed independent; legacy prediction correction: pass')

# Every archive reconstructs conditional alignment at exactly one old weight.
from tempfile import TemporaryDirectory
import pandas as pd
with TemporaryDirectory() as directory:
 path=Path(directory)/'old_weight.pt'
 recorded=measure_higher_order_alignment(weights,target,4,new_task_samples=8,
     trace_samples=8,seed=73,record_path=path,record_metadata={'old_checkpoint':'example.pt'})
 saved=torch.load(path,weights_only=False)
 assert saved['new_task_forms'].shape==(8,5) and saved['sphere_forms'].shape==(8,5)
 for p,result in recorded.items():
  forms=saved['new_task_forms'][:,p];norms=saved['gradient_squared_norms'].pow(p/2)
  trace=saved['sphere_forms'][:,p].mean()
  assert math.isclose(result['alignment'],float(forms.mean()/(trace*norms.mean())),rel_tol=1e-12)
  assert torch.allclose(saved['task_alignments'][p],forms/(trace*norms))
  assert math.isclose(result['mean_task_alignment'],float((forms/(trace*norms)).mean()),rel_tol=1e-12)
 assert path.with_suffix('.json').exists()
 try:
  measure_higher_order_alignment(weights,target,4,record_path=path)
  raise AssertionError('Existing weight record was overwritten')
 except FileExistsError:pass

theory=higher_order_estimate(4,2,3,2);radial=theory['radial_moment'];rows=[]
for seed,numerator,moment in [(1,2.,1.),(2,10.,10.)]:
 row=dict(d=3,L=2,r=2,p=4,mode='expected_new_task',seed=seed,effective_rank=2.,sigma=1.)
 for key,value in dict(numerator=numerator,gaussian_trace=1.,norm_moment=moment,
                      alignment=radial*numerator/moment).items():
  row[key]=value;row[key+'_se']=.1;row['theory_'+key]=theory[key];row['ratio_'+key]=value/theory[key]
 rows.append(row)
group=average_seeds(pd.DataFrame(rows)).iloc[0]
assert group.alignment==1.5*radial
assert not math.isclose(group.alignment,group.pooled_moments_alignment)
assert group.theory_alignment==theory['alignment']
print('Per-weight raw archives and averaging alignments without pooling moments: pass')
