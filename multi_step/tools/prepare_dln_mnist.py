"""Original-scale whitened MNIST regression data, matching Whitener.

The original loader replaces one-hot labels by Phi @ whitened_image. Thus
the regression samples are exactly realizable; no irreducible residual is
subtracted. Target scale is never normalized here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=717)
    args=p.parse_args();torch.set_num_threads(2)
    source=Path(args.data);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    ip=source/'train-images-idx3-ubyte';lp=source/'train-labels-idx1-ubyte'
    pixels=np.frombuffer(ip.read_bytes(),dtype=np.uint8,offset=16).reshape(-1,784).copy()
    digits=np.frombuffer(lp.read_bytes(),dtype=np.uint8,offset=8).copy()
    # CPU-generated noise makes the dataset independent of the assigned GPU.
    x=(torch.as_tensor(pixels,dtype=torch.float64)/255-.1307)/.3081
    x+=.01*torch.randn(x.shape,generator=torch.Generator().manual_seed(args.seed),dtype=torch.float64)
    x=x.to(args.device);gram=x.mT@x;values,vectors=torch.linalg.eigh(gram)
    inverse=(vectors*values.rsqrt()[None,:])@vectors.mT
    average_norm2=float(x.square().sum()/len(x))
    z=x@inverse
    whitening_error=float((z.mT@z-torch.eye(784,device=args.device)).abs().max())
    z_scaled=z*average_norm2**.5
    class_map=[1,2,4,7,9,0,3,5,6,8];inverse_class={digit:index for index,digit in enumerate(class_map)}
    targets={};ranks={}
    for rank in [2,4,6,8,10]:
        labels=torch.tensor([inverse_class[int(digit)%rank] for digit in digits],device=args.device)
        phi=torch.zeros(784,784,device=args.device,dtype=torch.float64)
        phi.index_add_(0,labels,z)
        target=phi.float().cpu();targets[rank]=target
        singular=torch.linalg.svdvals(phi)
        ranks[rank]=dict(singular_values=singular[:rank].tolist(),erank=float(singular.sum().square()/singular.square().sum()),
            labels=[inverse_class[digit] for digit in range(rank)])
    torch.save(dict(images=z_scaled.float().cpu(),targets=targets),out/'data.pt')
    metadata=dict(source='MNIST train',samples=len(digits),width=784,noise_seed=args.seed,noise_std=.01,
        normalization_mean=.1307,normalization_std=.3081,predefined_class_map=class_map,
        average_norm2=average_norm2,matrix_half_squared_loss_coefficient=2*average_norm2/(len(digits)*784),
        whitened_gram_max_error=whitening_error,rank_targets=ranks,
        regression_labels='Phi @ whitened_image; same as original Whitener.__call__',target_scaling=1.,
        target_spectrum_normalized=False,whitening_compute_dtype='float64',training_storage_dtype='float32',
        images_sha256=hashlib.sha256(ip.read_bytes()).hexdigest(),labels_sha256=hashlib.sha256(lp.read_bytes()).hexdigest())
    (out/'preparation.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
