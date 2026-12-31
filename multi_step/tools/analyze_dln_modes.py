"""Optional matrix-free negative-mode check for a completed native DLN run.

SciPy supplies the eigensolver; every matrix-vector product uses the same
original frozen-gradient HVP as SecondOrderApproximatedLossLandscape.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigsh
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.model.dln_graph import FrozenDLN
from core.model.dln_constraints import project
from core.dln_experiment import DLNExperiment, norm2, svd
from core.dln_variants import VariantDiagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--snapshot', type=Path, help='Analyze a saved intermediate displacement instead of endpoint.pt')
    parser.add_argument('--unit-mode', action='store_true', help='Use a unit perturbation instead of the endpoint component for weight geometry')
    parser.add_argument('--which', choices=['SA', 'LA'], default='SA', help='Smallest or largest algebraic curvature; LA checks the GD stability limit')
    args = parser.parse_args()
    torch.set_num_threads(1)
    initial = torch.load(args.run/'initial.pt', weights_only=False)
    endpoint = torch.load(args.snapshot or args.run/'endpoint.pt', weights_only=False)
    weights = [w.to(args.device).double() for w in initial['weights']]
    shapes, sizes = [w.shape for w in weights], [w.numel() for w in weights]
    offsets = np.cumsum([0]+sizes)
    dimension = sum(sizes)
    new = FrozenDLN(weights, initial['new_target'].to(args.device), initial['coefficient'])
    observer = DLNExperiment(args.output or args.run/('negative_modes' if args.which=='SA' else 'positive_modes'), 1)
    observer.w0 = weights
    observer.old_target = initial['old_target'].to(args.device)
    observer.new_target = initial['new_target'].to(args.device)
    observer.coefficient = initial['coefficient']
    observer.target_components = {key:value.to(args.device) for key,value in initial.get('target_components',{}).items()}
    observer.old = FrozenDLN(weights, initial['old_target'].to(args.device), initial['coefficient'])
    observer.trace, observer.dimension = initial['trace'], dimension
    observer.bases = []
    for w in weights:
        u, s, vh = svd(w, full_matrices=False)
        k = int((s.square().cumsum(0) < .95*s.square().sum()).sum()) + 1
        observer.bases.append((u, vh.mT, k))
    observer.variant_diagnostics = VariantDiagnostics(observer)

    def unpack(vector):
        return [torch.as_tensor(vector[offsets[i]:offsets[i+1]], device=args.device).reshape(shape)
                for i, shape in enumerate(shapes)]

    constraint = initial.get('update_constraint', 'none')
    if constraint != 'none' and initial.get('constraint_start_step', 0) != 0:
        raise ValueError('Delayed freezes have an affine prefix; this eigenmode comparison is for task-start freezes')

    def matvec(vector):
        # The frozen degrees of freedom change the operator to P H P.
        # Reuse the original HVP, projecting its input and output only.
        allowed = project(unpack(vector), observer.bases, constraint)
        result = project(new.hvp(allowed), observer.bases, constraint)
        return torch.cat([h.detach().flatten().cpu() for h in result]).numpy()

    operator = LinearOperator((dimension, dimension), matvec=matvec, dtype=np.float64)
    rng = np.random.default_rng(891)
    values, vectors = eigsh(operator, k=args.count, which=args.which, tol=1e-6,
                            v0=rng.standard_normal(dimension), ncv=max(24, 2*args.count+1))
    direction = torch.cat([d.double().flatten() for d in endpoint['direction']]).numpy()
    direction_norm = np.linalg.norm(direction)
    results = []
    for i, value in enumerate(values):
        mode = unpack(vectors[:, i])
        component = float(vectors[:,i]@direction)
        # Eigenvector signs/amplitudes are arbitrary. For physical new-weight
        # geometry use its actual component in the saved quadratic displacement.
        update = mode if args.unit_mode else [component*m for m in mode]
        log_scale = 0. if args.unit_mode else float(endpoint.get('log_scale',0.))
        old_scale = 1. if args.unit_mode else float(endpoint.get('old_scale',math.exp(-log_scale)))
        observer.record_variants(i, update, log_scale, old_scale)
        torch.save(dict(direction=[m.detach().cpu().clone() for m in update], log_scale=log_scale,
                        old_scale=old_scale,eigenvalue=float(value),unit_mode=args.unit_mode),
                   observer.directory/f'mode_{i}.pt')
        residual = np.linalg.norm(matvec(vectors[:, i])-value*vectors[:, i])/abs(value)
        outside = float(norm2([d-p for d,p in zip(mode,observer.project(mode))])/norm2(mode))
        results.append(dict(update_constraint=constraint, eigenvalue=float(value), relative_residual=float(residual),
                            alpha=observer.alpha(mode), outside_principal=outside,
                            endpoint_projection_energy=float((component/direction_norm)**2),
                            geometry_scale='unit' if args.unit_mode else ('snapshot_projection' if args.snapshot else 'endpoint_projection')))
    # Compare the measured displacement with its whole resolved negative subspace,
    # as well as with each individual eigenvector (important for near degeneracy).
    negative = values < -1e-8 * max(float(np.max(np.abs(values))), 1e-30)
    selected = vectors[:, negative]
    projected = selected @ (selected.T @ direction)
    retained = float(np.dot(projected, projected) / max(direction_norm**2, 1e-280))
    cluster = dict(count=int(negative.sum()), projection_energy=retained,
                   alpha=observer.alpha(unpack(projected)) if retained > 1e-20 else None,
                   endpoint_alpha=observer.alpha(unpack(direction)),
                   update_constraint=constraint,
                   eigenvalue_range=[float(values[negative].min()), float(values[negative].max())] if negative.any() else None,
                   note='Resolved negative directions only; not a claim that every negative mode was computed.')
    hd = matvec(direction)
    rayleigh = float(direction @ hd / max(direction_norm**2, 1e-280))
    minimum = float(values.min())
    # A large degenerate eigenspace need not overlap a few arbitrary eigenvectors.
    # The endpoint residual tests membership without choosing a basis in that space.
    cluster.update(endpoint_new_rayleigh=rayleigh,
                   endpoint_residual_to_minimum=float(np.linalg.norm(hd-minimum*direction) /
                       max(abs(minimum)*direction_norm, 1e-280)))
    (observer.directory/'negative_subspace.json').write_text(json.dumps(cluster, indent=2))
    observer.flush()
    (observer.directory/'modes.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
