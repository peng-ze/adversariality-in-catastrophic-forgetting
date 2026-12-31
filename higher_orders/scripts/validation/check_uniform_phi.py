"""Check the original Whitener and rotated regression targets on a small dataset."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from contextlib import redirect_stdout
from io import StringIO
import torch
from core.data.dataset import Whitener,TaskDataLoader,TaskConfig

torch.set_num_threads(2)
torch.manual_seed(95)
images=torch.randn(64,1,2,2)
dataset=[dict(image=x,label=i%2,index=i) for i,x in enumerate(images)]
with redirect_stdout(StringIO()):
    torch.manual_seed(771)
    original=Whitener(dataset,4,torch.device('cpu'))
    torch.manual_seed(771)
    flat=Whitener(dataset,4,torch.device('cpu'),uniform_phi=True,rank=2)
assert torch.equal(original.preconditioner,flat.preconditioner)
assert torch.equal(original.noises,flat.noises)
s=torch.linalg.svdvals(flat.get_Phi().double())
assert torch.allclose(s[:2],s[:2].mean().expand(2),rtol=1e-6,atol=1e-8)
assert float(s[2:].norm())<1e-7
assert torch.allclose(flat.weight.norm(),original.weight.norm(),rtol=1e-6)
u,_,vh=torch.linalg.svd(original.weight.double(),full_matrices=False)
uf,_,vf=torch.linalg.svd(flat.weight.double(),full_matrices=False)
assert torch.allclose(u[:,:2]@u[:,:2].T,uf[:,:2]@uf[:,:2].T,atol=1e-6)
assert torch.allclose(vh[:2].T@vh[:2],vf[:2].T@vf[:2],atol=1e-6)
config=TaskConfig(name='test',input_type='image',output_type='class',increment_type='domain',
    data_root='',num_classes=4,task_num=2,init_cls_num=4,inc_cls_num=4,
    batch_size=64,validation_size=64,rank=2,whitened=True,uniform_phi=True)
loader=TaskDataLoader(dataset,batch_size=64,shuffle=False,task_config=config,
                      device='cpu',whitener=flat,num_workers=0)
for rotated in (False,True):
    loader.random_rotator.activated=rotated
    with redirect_stdout(StringIO()):batch=next(iter(loader))
    x=batch['image'].flatten(1);phi=loader.get_effective_Phi()
    assert torch.allclose(batch['regression'],x@phi.T,rtol=1e-5,atol=1e-6)
    assert torch.allclose(x.T@x,flat.average_norm.square()*torch.eye(4),rtol=1e-5,atol=1e-5)
    assert torch.allclose(torch.linalg.svdvals(phi)[:2],s[:2].float(),rtol=1e-6,atol=1e-6)
try:
    Whitener.equalize_nonzero_singular_values(original.weight,rank=3)
    raise AssertionError('Wrong rank was accepted')
except ValueError:pass
print('Original Whitener: flat nonzero spectrum, rank/norm/subspaces preserved; old/new regression targets and covariance agree.')
