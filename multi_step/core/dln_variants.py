"""Common, read-only diagnostics for cumulative DLN update variants.

P/N always refer to the fixed old weight's output/input singular spaces.
Weight geometry uses W0 + delta, rather than the spectrum of delta itself.
"""
import math
import torch
from .model.dln_constraints import project


def spectrum(x):
    return torch.linalg.svdvals(x, **({'driver': 'gesvd'} if x.is_cuda else {}))


def erank(s):
    return float(s.sum().square() / s.square().sum().clamp_min(1e-280))


def blocks(x, basis):
    u, v, k = basis
    left = u[:, :k] @ (u[:, :k].mT @ x)
    right = (x @ v[:, :k]) @ v[:, :k].mT
    pp = u[:, :k] @ (u[:, :k].mT @ x @ v[:, :k]) @ v[:, :k].mT
    return pp, left-pp, right-pp, x-left-right+pp


def variants(delta, bases):
    """One list to traverse; no mutation of model weights or optimizer state."""
    pp = [blocks(d, b)[0] for d, b in zip(delta, bases)]
    removed = [delta[0]-blocks(delta[0], bases[0])[1]] + delta[1:]
    boundaries = list(removed)
    boundaries[-1] = boundaries[-1]-blocks(delta[-1], bases[-1])[2]
    sources = [('raw', delta), ('remove_input_pn', removed),
               ('remove_boundary_half', boundaries), ('principal', pp),
               ('remove_input_nonprincipal', project(delta, bases, 'input_nonprincipal')),
               ('remove_input_layer', project(delta, bases, 'input_layer'))]
    for name, vector in sources:
        yield name, vector, 0.
    for name, source in [('restore_raw', delta), ('restore_after_input_pn', removed),
                         ('restore_after_boundary_half', boundaries),
                         ('restore_principal', pp)]:
        rebuilt, errors = [], []
        for d, (u, v, _) in zip(source, bases):
            s = spectrum(d)
            x = (u*s) @ v.mT
            rebuilt.append(x)
            errors.append(float((spectrum(x)-s).norm()/s.norm().clamp_min(1e-280)))
        yield name, rebuilt, max(errors)


def scaled_product(weights):
    result = torch.eye(weights[0].shape[1], device=weights[0].device, dtype=weights[0].dtype)
    log_scale = 0.
    for w in weights:
        scale = w.abs().max().clamp_min(1e-280)
        result = (w/scale) @ result
        post = result.abs().max().clamp_min(1e-280)
        result = result/post
        log_scale += float(scale.log()+post.log())
    return result, log_scale


def propagation_efficiency(weights, spectra=None):
    """Actual product energy / maximum product energy for these singular values."""
    spectra = spectra if spectra is not None else [spectrum(w) for w in weights]
    logs = sum(s.clamp_min(1e-280).log() for s in spectra)
    optimum = torch.logsumexp(2*logs, dim=0)
    actual, scale = scaled_product(weights)
    energy = actual.square().sum()
    if any(float(s.square().sum()) == 0 for s in spectra):
        return float('nan')
    return float((energy.log()+2*scale-optimum).exp())


class VariantDiagnostics:
    def __init__(self, observer):
        self.observer = observer
        weights = observer.w0
        identity = torch.eye(weights[0].shape[0], device=weights[0].device, dtype=weights[0].dtype)
        self.prefix, self.suffix = [identity], [None]*len(weights)+[identity]
        for w in weights:
            self.prefix.append(w @ self.prefix[-1])
        for i in reversed(range(len(weights))):
            self.suffix[i] = self.suffix[i+1] @ weights[i]
        self.context_spectra = [(spectrum(self.suffix[i+1]), spectrum(self.prefix[i]))
                               for i in range(len(weights))]
        u,s,vh = torch.linalg.svd(observer.old_target, full_matrices=False,
                                **({'driver':'gesvd'} if observer.old_target.is_cuda else {}))
        rank = int((s > s[0]*1e-6).sum())
        self.task_basis = (u, vh.mT, rank)

    @torch.no_grad()
    def propagation_factors(self, vector, spectra=None, propagated=None):
        spectra = spectra if spectra is not None else [spectrum(d) for d in vector]
        propagated = propagated if propagated is not None else [
            self.suffix[i+1]@d@self.prefix[i] for i,d in enumerate(vector)]
        actual = sum(z.square().sum() for z in propagated)
        optimum = sum((ss*s*ps).square().sum() for s,(ss,ps) in zip(spectra,self.context_spectra))
        energy = sum(d.square().sum() for d in vector)
        # This is an energy-weighted aggregate of old-context efficiencies,
        # rather than an unweighted mean of the per-layer ratios.
        return dict(update_old_context_efficiency=float(actual/optimum.clamp_min(1e-280)),
                    optimal_propagated_energy_per_update_energy=float(optimum/energy.clamp_min(1e-280)))

    @torch.no_grad()
    def measure(self, step, name, delta, reference_energy, log_scale=0., old_scale=1.):
        obs = self.observer
        energy = sum(d.square().sum() for d in delta)
        denominator = energy.clamp_min(1e-280)
        removed = [delta[0]-blocks(delta[0], obs.bases[0])[1]]+delta[1:]
        boundaries = list(removed)
        boundaries[-1] = boundaries[-1]-blocks(delta[-1], obs.bases[-1])[2]
        pp = [blocks(d,b)[0] for d,b in zip(delta,obs.bases)]
        row = dict(step=step, condition=name, alpha=obs.alpha(delta),
                   alpha_without_input_pn=obs.alpha(removed), alpha_principal=obs.alpha(pp),
                   alpha_without_boundary_half=obs.alpha(boundaries),
                   retained_energy=float(energy/reference_energy.clamp_min(1e-280)),
                   log_update_energy=float(energy.log())+2*log_scale,
                   weight_log_scale=log_scale, old_weight_scale=old_scale)
        # In normalized quadratic evolution, this is proportional to physical
        # W0+exp(log_scale)*delta, NOT W0+delta with the scale discarded.
        weights = [old_scale*w+d for w,d in zip(obs.w0,delta)]
        layer_rows, spectra, principal_spectra, propagated = [], [], [], []
        update_spectra = []
        totals = dict.fromkeys(['PP','PN','NP','NN'], 0.)
        principal_product = None
        for i,(d,w,basis) in enumerate(zip(delta,weights,obs.bases)):
            u,v,k = basis
            parts = blocks(d,basis)
            energies = [p.square().sum() for p in parts]
            local_energy = d.square().sum().clamp_min(1e-280)
            closure = float((sum(energies)-d.square().sum()).abs()/local_energy)
            assert closure < 1e-8, (name,i,closure)
            s, sp, ds = spectrum(w), spectrum(u[:,:k].mT@w@v[:,:k]), spectrum(d)
            spectra.append(s); principal_spectra.append(sp)
            update_spectra.append(ds)
            core = u[:,:k].mT@w@v[:,:k]
            principal_product = core if i == 0 else core @ (v[:,:k].mT@obs.bases[i-1][0][:,:obs.bases[i-1][2]]) @ principal_product
            principal_product /= principal_product.abs().max().clamp_min(1e-280)
            zi = self.suffix[i+1] @ d @ self.prefix[i]
            propagated.append(zi)
            ss, ps = self.context_spectra[i]
            item = dict(step=step,condition=name,layer=i,
                        erank_full=erank(s),erank_principal=erank(sp),
                        update_erank_full=erank(ds),update_erank_principal=erank(spectrum(u[:,:k].mT@d@v[:,:k])),
                        principal_fraction=float(sp.square().sum()/s.square().sum().clamp_min(1e-280)),
                        weight_old_context_efficiency=propagation_efficiency([self.prefix[i],w,self.suffix[i+1]],[ps,s,ss]),
                        update_old_context_efficiency=propagation_efficiency([self.prefix[i],d,self.suffix[i+1]],[ps,ds,ss]),
                        energy_closure_error=closure)
            for label,value in zip(totals,energies):
                fraction = float(value/denominator)
                totals[label] += fraction
                item[label] = fraction
                item[label+'_within_layer'] = float(value/local_energy)
            item['half_principal'] = item['PN']+item['NP']
            item['outside_principal'] = item['half_principal']+item['NN']
            layer_rows.append(item)
        row.update(totals)
        row.update(half_principal=totals['PN']+totals['NP'],
                   outside_principal=totals['PN']+totals['NP']+totals['NN'],
                   input_pn=layer_rows[0]['PN'],
                   output_np=layer_rows[len(delta)-1]['NP'],
                   weight_propagation_efficiency=propagation_efficiency(weights,spectra))
        product, product_scale = scaled_product(weights)
        physical_product_scale = product_scale + len(weights)*log_scale
        product_energy = product.square().sum().clamp_min(1e-280)
        for label,part in zip(['PP','PN','NP','NN'],blocks(product,self.task_basis)):
            row['product_task_'+label] = float(part.square().sum()/product_energy)
        row['log_product_energy'] = float(product_energy.log())+2*physical_product_scale
        # Stable physical loss even when a frozen-quadratic trajectory grows
        # beyond floating-point range. A log loss is still meaningful there.
        common_scale = max(0.,physical_product_scale)
        residual = product*math.exp(physical_product_scale-common_scale)-obs.new_target*math.exp(-common_scale)
        row['log_new_loss'] = math.log(.5*obs.coefficient)+float(residual.square().sum().log())+2*common_scale
        for label,component in getattr(obs,'target_components',{}).items():
            overlap = float((product*component).sum())
            row['product_'+label+'_cosine'] = overlap/float(product_energy.sqrt()*component.norm().clamp_min(1e-280))
            if physical_product_scale < 600:
                row['product_'+label+'_fit_coefficient'] = overlap*math.exp(physical_product_scale)/float(component.square().sum().clamp_min(1e-280))
        for label,full,principal in [('product',spectrum(product),spectrum(principal_product)),
                                      ('block_diagonal',torch.cat(spectra),torch.cat(principal_spectra))]:
            layer_rows.append(dict(step=step,condition=name,layer=label,
                                   erank_full=erank(full),erank_principal=erank(principal)))
            row['weight_'+label+'_erank_full'] = erank(full)
            row['weight_'+label+'_erank_principal'] = erank(principal)
        flat = torch.stack([z.flatten() for z in propagated])
        gram = flat@flat.mT
        individual = gram.diagonal().sum().clamp_min(1e-280)
        total = gram.sum().clamp_min(0.)
        row['update_propagation_coherence'] = float(total/individual)
        row['negative_cross_energy_ratio'] = float(-gram.clamp_max(0).sum()/individual)
        row['alpha_gauss_newton'] = float(obs.dimension*obs.coefficient*total/(obs.trace*denominator))
        row['alpha_residual_hessian'] = row['alpha']-row['alpha_gauss_newton']
        row.update(self.propagation_factors(delta, update_spectra, propagated))
        pair_rows = []
        for i in range(len(delta)):
            for j in range(i+1,len(delta)):
                pair_rows.append(dict(step=step,condition=name,layer_i=i,layer_j=j,
                                      propagated_inner_product=float(gram[i,j]),
                                      propagated_cosine=float(gram[i,j]/(gram[i,i]*gram[j,j]).sqrt().clamp_min(1e-280)),
                                      cross_over_individual_energy=float(2*gram[i,j]/individual)))
        return row, layer_rows, pair_rows
