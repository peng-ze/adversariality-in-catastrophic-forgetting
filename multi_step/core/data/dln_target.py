"""Controlled high-rank target component, orthogonal to both task components."""
import torch


def add_nonprincipal_target(old, primary, old_rank, new_rank, count, scale, seed):
    assert 0 < count <= old.shape[0] and scale > 0
    decomposition = lambda x: torch.linalg.svd(x.double(), full_matrices=False,
                                               **({'driver': 'gesvd'} if x.is_cuda else {}))
    u0,s0,v0 = decomposition(old)
    u1,_,v1 = decomposition(primary)
    generator = torch.Generator().manual_seed(seed)
    complements = []
    for old_basis,new_basis in [(u0[:,:old_rank],u1[:,:new_rank]),
                                (v0[:old_rank].mT,v1[:new_rank].mT)]:
        joined = torch.cat([old_basis,new_basis],dim=1)
        u,s,_ = decomposition(joined)
        rank = int((s > 1e-6*s[0]).sum())
        assert count <= old.shape[0]-rank, 'NN rank exceeds joint task complement'
        basis = u[:,:rank]
        # Same full draw across ranks gives nested NN directions in a rank grid.
        random = torch.randn(old.shape[0],old.shape[0],generator=generator,dtype=torch.float64).to(old.device)
        random -= basis@(basis.mT@random)
        q,r = torch.linalg.qr(random[:,:count],mode='reduced')
        q *= r.diagonal().sign()[None,:]
        assert float((basis.mT@q).norm()) < 1e-7
        complements.append(q)
    nn = scale*s0[0]*(complements[0]@complements[1].mT)
    return (primary.double()+nn).to(old), nn.to(old)
