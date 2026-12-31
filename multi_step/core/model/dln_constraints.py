"""Fixed old-space constraints, shared by optimizer updates and mode analysis.

The first letter is the output side. Input-nonprincipal means PN + NN in
layer zero; NP remains allowed. A post-hoc filter is not a training freeze.
"""
import torch


MODES = ('none', 'principal', 'no_nn', 'input_nonprincipal', 'input_layer')


def project(vector, bases, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown DLN update constraint: {mode}')
    if mode == 'none':
        return list(vector)
    result = []
    for i, (x, (u, v, k)) in enumerate(zip(vector, bases)):
        up, vp = u[:, :k], v[:, :k]
        if mode == 'input_layer':
            y = torch.zeros_like(x) if i == 0 else x
        elif mode == 'input_nonprincipal':
            y = (x @ vp) @ vp.mT if i == 0 else x
        else:
            left, right = up @ (up.mT @ x), (x @ vp) @ vp.mT
            pp = up @ (up.mT @ x @ vp) @ vp.mT
            y = pp if mode == 'principal' else left + right - pp
        result.append(y)
    return result


@torch.no_grad()
def old_bases(weights, threshold=.95):
    result = []
    for w in weights:
        u, s, vh = torch.linalg.svd(w, full_matrices=False,
                                   **({'driver': 'gesvd'} if w.is_cuda else {}))
        k = int((s.square().cumsum(0) < threshold*s.square().sum()).sum()) + 1
        result.append((u, vh.mT, k))
    return result
