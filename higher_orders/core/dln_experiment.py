"""Read-only measurements for the final DLN experiments.

All variants are cumulative displacements evaluated with the same frozen old
Hessian. They never replace training updates. Relative signs are part of
singular-vector mismatch, not a separate mechanism.
"""
import csv
from pathlib import Path
import numpy as np
import torch
from .model.dln_graph import FrozenDLN, regression_loss
from .dln_variants import VariantDiagnostics, variants


def svd(matrix, **kwargs):
    # QR-based CUDA SVD is reliable for the almost rank-deficient DLN updates.
    return torch.linalg.svd(matrix, **kwargs, **({'driver': 'gesvd'} if matrix.is_cuda else {}))


def svdvals(matrix):
    return torch.linalg.svdvals(matrix, **({'driver': 'gesvd'} if matrix.is_cuda else {}))


def norm2(vector):
    return sum(x.double().square().sum() for x in vector)


def erank(spectrum):
    return float(spectrum.sum().square() / spectrum.square().sum().clamp_min(1e-280))


class DLNExperiment:
    def __init__(self, directory, steps, threshold=.95, diagnostic_steps=None, dense_steps=200):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps, self.threshold = steps, threshold
        # Resolve the early platform onset without replaying a denser prefix.
        self.points = set(range(1, min(dense_steps, steps)+1)) | set(np.geomspace(10, max(10, steps), 70).astype(int)) | {steps}
        self.geometry_points = {0, 1, 10, 20, 30, 100, 300, 1000, 3000, steps}
        self.geometry_points.update(diagnostic_steps or [])
        self.rows, self.layers, self.variants = [], [], []
        self.variant_layers, self.variant_pairs = [], []

    @torch.no_grad()
    def start(self, model, old_loader, new_loader):
        self.w0 = [w.detach().double().clone() for w in model.get_weights(model.task_idx)]
        self.old_target = old_loader.get_effective_Phi().double()
        self.new_target = new_loader.get_effective_Phi().double()
        self.target_components = {key:value.detach().double() for key,value in
                                  getattr(new_loader, 'target_components', {}).items()}
        self.coefficient = float(2 * old_loader.whitener.average_norm.double().square() /
                                 (len(old_loader.dataset) * self.old_target.shape[0]))
        self.old = FrozenDLN(self.w0, self.old_target, self.coefficient)
        self.new = FrozenDLN(self.w0, self.new_target, self.coefficient)
        self.trace = float(self.old.trace())
        self.dimension = sum(w.numel() for w in self.w0)
        self.bases = []
        for w in self.w0:
            u, s, vh = svd(w, full_matrices=False)
            k = int((s.square().cumsum(0) < self.threshold * s.square().sum()).sum()) + 1
            self.bases.append((u, vh.mT, k))
        torch.save(dict(weights=[w.cpu() for w in self.w0], old_target=self.old_target.cpu(),
                        new_target=self.new_target.cpu(), coefficient=self.coefficient,
                        trace=self.trace, dimension=self.dimension,
                        target_components={key:value.cpu() for key,value in self.target_components.items()},
                        diagnostic_steps=sorted(t for t in self.geometry_points if t <= self.steps),
                        update_constraint=getattr(model, 'update_constraint', 'none'),
                        constraint_start_step=getattr(model, 'constraint_start_step', 0),
                        diagnostic_schema=3), self.directory / 'initial.pt')
        self.variant_diagnostics = VariantDiagnostics(self)
        self.record_geometry(0, self.w0)

    def project(self, vector):
        return [u[:, :k] @ (u[:, :k].mT @ d @ v[:, :k]) @ v[:, :k].mT
                for d, (u, v, k) in zip(vector, self.bases)]

    def alpha(self, vector):
        hd = self.old.hvp(vector)
        return float(self.dimension * sum((d * h).sum() for d, h in zip(vector, hd)) /
                     (self.trace * norm2(vector).clamp_min(1e-280)))

    @torch.no_grad()
    def record(self, model, step, learning_rate):
        quadratic = bool(getattr(model, 'stable_quadratic', False))
        if quadratic:
            delta = [d.double() for d in model.normalized_delta]
            log_scale = model.quadratic_log_scale
            old_scale = model.quadratic_forcing_scale
            # Uniform scaling preserves physical weight spectra and product eranks.
            weights = [w0 * model.quadratic_forcing_scale + d for w0, d in zip(self.w0, delta)]
        else:
            weights = [w.detach().double() for w in model.get_weights(model.task_idx)]
            delta = [w - w0 for w, w0 in zip(weights, self.w0)]
            log_scale = 0.
            old_scale = 1.
        if step in self.points:
            projected = self.project(delta)
            energy = norm2(delta)
            row = dict(step=step, alpha=self.alpha(delta), alpha_principal=self.alpha(projected),
                       learning_rate=learning_rate,
                       outside_principal=float(norm2([d-p for d,p in zip(delta,projected)]) / energy),
                       log_update_energy=float(energy.log()) + 2*log_scale)
            if not quadratic:
                with torch.enable_grad():
                    current = [w.detach().requires_grad_(True) for w in weights]
                    actual = torch.autograd.grad(regression_loss(current, self.new_target, self.coefficient), current)
                linear = [g.detach()+h for g,h in zip(self.new.grad_graph,self.new.hvp(delta))]
                error = norm2([x-y for x,y in zip(actual,linear)]).sqrt()
                # Reuse this trajectory for the paper's forgetting decomposition.
                # alpha already contains the exact frozen old-Hessian quadratic form;
                # no additional HVP algorithm or stochastic trace estimate is needed.
                old_first = sum((d*g.detach()).sum() for d,g in zip(delta,self.old.grad_graph))
                old_second = .5*row['alpha']*self.trace*energy/self.dimension
                row.update(old_forgetting=float(regression_loss(weights,self.old_target,self.coefficient)-self.old.initial_loss),
                           old_first_order=float(old_first),
                           old_second_order=float(old_first+old_second),
                           old_random_second_order=float(.5*self.trace*energy/self.dimension))
                row.update(taylor_relative_error=float(error/norm2(actual).sqrt().clamp_min(1e-280)),
                           taylor_error_over_initial=float(error/norm2(self.new.grad_graph).sqrt()),
                           new_relative_loss=float(regression_loss(weights,self.new_target,self.coefficient)/self.new.initial_loss))
            self.rows.append(row)
        if step in self.geometry_points:
            self.record_geometry(step, weights)
        # Early variants distinguish internal mismatch from nonprincipal growth
        # when a short initial plateau ends; the training update is unchanged.
        if step in self.geometry_points:
            self.record_variants(step, delta, log_scale, old_scale)
            snapshots = self.directory / "snapshots"
            snapshots.mkdir(exist_ok=True)
            torch.save(dict(direction=[d.cpu() for d in delta], log_scale=log_scale,
                            old_scale=old_scale, step=step), snapshots/f"step_{step}.pt")
        if step == self.steps:
            torch.save(dict(direction=[d.cpu() for d in delta], log_scale=log_scale,
                            normalized_weights=[w.cpu() for w in weights], old_scale=old_scale), self.directory/'endpoint.pt')
        if step in self.points or step in self.geometry_points:
            self.flush()

    @torch.no_grad()
    def record_variants(self, step, delta, log_scale=0., old_scale=1.):
        # Every variant passes through exactly the same measurements. These
        # vectors are temporary diagnostic objects, never optimizer updates.
        for condition, vector, spectrum_error in variants(delta, self.bases):
            row, layers, pairs = self.variant_diagnostics.measure(
                step, condition, vector, norm2(delta), log_scale, old_scale)
            row['spectrum_error'] = spectrum_error
            self.variants.append(row)
            self.variant_layers.extend(layers)
            self.variant_pairs.extend(pairs)
            if condition == 'raw':
                # Preserve the previous energy-row format for existing figures.
                for layer in layers:
                    if isinstance(layer['layer'], int):
                        self.variants.append(dict(step=step,condition=f"layer_{layer['layer']}_energy",
                                                  **{key:layer[key] for key in ['PP','PN','NP','NN']}))

    @torch.no_grad()
    def record_geometry(self, step, weights):
        full_product = None
        principal_product = None
        all_s, principal_s = [], []
        for layer,(w,(u,v,k)) in enumerate(zip(weights,self.bases)):
            core=u[:,:k].mT@w@v[:,:k]
            s=svdvals(w);sp=svdvals(core)
            all_s.append(s);principal_s.append(sp)
            self.layers.append(dict(step=step,layer=layer,erank_full=erank(s),erank_principal=erank(sp),
                                    principal_fraction=float(sp.square().sum()/s.square().sum())))
            scaled=w/w.abs().max().clamp_min(1e-280)
            full_product=scaled if full_product is None else scaled@full_product
            full_product=full_product/full_product.abs().max().clamp_min(1e-280)
            if principal_product is None:principal_product=core
            else:principal_product=core@(v[:,:k].mT@self.bases[layer-1][0][:,:self.bases[layer-1][2]])@principal_product
            principal_product=principal_product/principal_product.abs().max().clamp_min(1e-280)
        self.layers.append(dict(step=step,layer='product',erank_full=erank(svdvals(full_product)),
                                erank_principal=erank(svdvals(principal_product))))
        self.layers.append(dict(step=step,layer='block_diagonal',erank_full=erank(torch.cat(all_s)),
                                erank_principal=erank(torch.cat(principal_s))))

    def flush(self):
        for name,rows in [('metrics',self.rows),('geometry',self.layers),('variants',self.variants),
                          ('variant_geometry',self.variant_layers), ('variant_cross_terms',self.variant_pairs)]:
            if not rows:continue
            columns=list(dict.fromkeys(key for row in rows for key in row))
            with (self.directory/f'{name}.csv').open('w') as handle:
                writer=csv.DictWriter(handle,fieldnames=columns)
                writer.writeheader();writer.writerows(rows)
