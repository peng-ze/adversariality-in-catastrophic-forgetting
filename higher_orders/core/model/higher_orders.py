"""Higher-order DLN alignment: three-factor estimates and first-step measurements."""

from __future__ import annotations

from typing import Optional, Sequence
from pathlib import Path

import torch
from torch import Tensor

from .alignment_change import _DLNFinetune
from ..utils import AvoidDeepCopy


# Functions below use derivative forms (without the Taylor 1/p! factor).
def higher_order_estimate(p, L, d, r, sigma=1.0, coefficient=1.0, step_size=1.0):
    """All three paper estimates and their ratio, for full square uniform-rank DLNs.

    coefficient multiplies 1/2*||product-target||_F^2; sigma is the product's
    nonzero singular value. The Haar approximation requires r**2/d << 1.
    """
    from math import comb, factorial, prod
    if p % 2 or not 2 <= p <= 2*L or not 1 <= r <= d:
        raise ValueError('Require even 2<=p<=2L and 1<=r<=d')
    C = lambda n, k: comb(n, k) if 0 <= k <= n else 0
    def beta(u, v):
        first = sum((C(L,a)*C(L,p-a)-C(L-1,a-1)*C(L-1,p-a-1))
                    *C(a,u)*C(p-a,v) for a in range(1,L+1) if 1 <= p-a <= L)
        return first + sum(C(L-1,a)*C(L-1,p-2-a)*(
            C(a+1,u)*C(p-2-a,v)+C(a,u)*C(p-1-a,v))
            for a in range(L) if 0 <= p-2-a < L)
    b00,b11,b20,b22,b31,b40 = (beta(u,v) for u,v in
                             [(0,0),(1,1),(2,0),(2,2),(3,1),(4,0)])
    c1 = b00+2*b20/d+(4*b40+2*b31+2*b22)/d**2
    c2, c3 = b11/d+(2*b40+4*b31)/d**2, b22/d**2
    k = p//2
    H = r*(c1+r*(c2+r*c3))
    mu = (L+1)*r+(L-1)*r*r/d
    K = mu**k + (2*k*(k-1)*L*L*r/d*mu**(k-2) if k>=2 else 0)
    S = (d**(L+1) if k==L else d**k*r*sum(
        C(k+1,j)*C(L-k-1,j-1)*(r/d)**(j-1)
        for j in range(1,min(k+1,L-k)+1)))
    radial = prod(L*d*d+2*j for j in range(k))
    A = coefficient*(abs(step_size)*coefficient)**p*factorial(p)/2*sigma**(2+(2-2/L)*p)
    numerator = A*H
    norm = (abs(step_size)*coefficient)**p*sigma**((2-1/L)*p)*K
    trace = coefficient*factorial(p)/2*sigma**(2-p/L)*S
    return dict(numerator=numerator, norm_moment=norm, gaussian_trace=trace,
                sphere_trace=trace/radial, alignment=radial*H/(S*K),
                radial_moment=radial, A=A, c1=c1, c2=c2, c3=c3,
                leading_alignment=radial*b00*r/((d**(L+1) if k==L else (k+1)*d**k*r)*((L+1)*r)**k))


@torch.no_grad()
def random_task_gradients(weights, target, count, generator, coefficient=1., target_factor=None):
    """Full-batch gradients for independent Haar rotations of a fixed old task.

    A thin signed QR rotates only the target's row space; this has exactly the
    same target law as target @ Q.T with a full Haar Q. No training weights move.
    """
    from .dln_graph import product
    d = weights[0].shape[1]
    if target_factor is None:
        u,s,_ = torch.linalg.svd(target, full_matrices=False)
        rank = int((s > s.max()*max(target.shape)*torch.finfo(s.dtype).eps).sum())
        target_factor = u[:,:rank]*s[:rank]
    rank = target_factor.shape[1]
    noise = torch.randn(count,d,rank,device=target.device,dtype=target.dtype,generator=generator)
    q,tri = torch.linalg.qr(noise, mode='reduced')
    q = q*torch.where(tri.diagonal(dim1=-2,dim2=-1)>=0,1.,-1.).unsqueeze(-2)
    new_targets = target_factor @ q.mT
    residual = product(weights)-new_targets
    prefix = [torch.eye(d,device=target.device,dtype=target.dtype)]
    for w in weights:
        prefix.append(w@prefix[-1])
    suffix = torch.eye(target.shape[0],device=target.device,dtype=target.dtype)
    gradients = [None]*len(weights)
    for i in reversed(range(len(weights))):
        gradients[i] = coefficient*(suffix.mT@residual@prefix[i].mT)
        suffix = suffix@weights[i]
    return gradients


@torch.no_grad()
def measure_higher_order_alignment(weights, target, p_max, *, updates=None,
        new_task_samples=512, trace_samples=512, batch_size=16, coefficient=1.,
        seed=0, frozen_head=False, record_path=None, record_metadata=None):
    """Ratio of sample means, with a fixed old task and independent sphere draws.

    Pass updates for one concrete displacement; otherwise average over newly
    generated tasks. Uses the existing exact DLN loss polynomial, not a model
    of its coefficients. Returned forms are derivatives, not Taylor terms.
    """
    from math import factorial, prod
    from .dln_graph import directional_loss_coefficients
    if record_path is not None:
        record_path=Path(record_path)
        if record_path.exists() or record_path.with_suffix('.json').exists():
            raise FileExistsError(f'Measurement already recorded: {record_path}')
    p_max = min(p_max,2*len(weights))
    if min(new_task_samples,trace_samples,batch_size)<1:
        raise ValueError('Sample counts and batch_size must be positive')
    generator = torch.Generator(device=weights[0].device).manual_seed(seed)
    mask = [True]*len(weights)
    mask[-1] = not frozen_head
    n = sum(w.numel() for w,active in zip(weights,mask) if active)
    factors = torch.tensor([factorial(p) for p in range(p_max+1)],device=target.device,dtype=torch.float64)
    actual, norms, sphere = [], [], []
    target_factor = None
    if updates is None:
        u,s,_ = torch.linalg.svd(target,full_matrices=False)
        rank = int((s>s.max()*max(target.shape)*torch.finfo(s.dtype).eps).sum())
        target_factor = u[:,:rank]*s[:rank]
    count = new_task_samples if updates is None else 1
    for offset in range(0,count,batch_size):
        size = min(batch_size,count-offset)
        direction = (random_task_gradients(weights,target,size,generator,coefficient,target_factor)
                     if updates is None else [torch.zeros_like(w) if x is None else x
                                              for w,x in zip(weights,updates)])
        direction = [x if active else torch.zeros_like(x) for x,active in zip(direction,mask)]
        values = directional_loss_coefficients(weights,target,direction,coefficient,p_max)*factors
        actual.append(values.reshape(-1,p_max+1))
        norms.append(sum(x.double().square().sum((-2,-1)) for x in direction).reshape(-1))
    # Independent samples for the isotropic denominator, all normalized jointly.
    for offset in range(0,trace_samples,batch_size):
        size = min(batch_size,trace_samples-offset)
        direction = [torch.randn((size,*w.shape),device=w.device,dtype=w.dtype,generator=generator)
                     if active else torch.zeros((size,*w.shape),device=w.device,dtype=w.dtype)
                     for w,active in zip(weights,mask)]
        length = sum(x.double().square().sum((-2,-1)) for x in direction).sqrt()
        direction = [x/length.to(x.dtype)[:,None,None] for x in direction]
        sphere.append(directional_loss_coefficients(weights,target,direction,coefficient,p_max)*factors)
    actual, norms, sphere = torch.cat(actual),torch.cat(norms),torch.cat(sphere)
    def mean_se(x):
        return float(x.mean()), float(x.std(unbiased=True)/len(x)**.5) if len(x)>1 else 0.
    result = {};task_alignments={}
    for p in range(2,p_max+1,2):
        num,num_se = mean_se(actual[:,p])
        moment,moment_se = mean_se(norms.pow(p/2))
        trace,trace_se = mean_se(sphere[:,p])
        radial = prod(n+2*j for j in range(p//2))
        alignment = num/(trace*moment) if trace and moment else float('nan')
        task_alignments[p] = actual[:,p]/(trace*norms.pow(p/2))
        mean_task_alignment,task_se = mean_se(task_alignments[p])
        mean_task_alignment_se = (task_se**2+(mean_task_alignment*trace_se/trace)**2)**.5 if trace else float('nan')
        joint = actual[:,p]/num-norms.pow(p/2)/moment if num and moment else None
        relative_var = (float(joint.var(unbiased=True))/len(joint)
                        if joint is not None and len(joint)>1 else 0.)
        relative_var += (trace_se/trace)**2 if trace else float('nan')
        result[p] = dict(numerator=num,norm_moment=moment,sphere_trace=trace,
                         gaussian_trace=radial*trace,gaussian_trace_se=radial*trace_se,
                         alignment=alignment,alignment_se=abs(alignment)*relative_var**.5,
                         mean_task_alignment=mean_task_alignment,mean_task_alignment_se=mean_task_alignment_se,
                         numerator_se=num_se,norm_moment_se=moment_se,sphere_trace_se=trace_se,
                         task_samples=count,trace_samples=trace_samples)
    if record_path is not None:
        import hashlib,json
        def fingerprint(tensors):
            digest=hashlib.sha256()
            for tensor in tensors:
                value=tensor.detach().cpu().contiguous()
                digest.update(str((tuple(value.shape),str(value.dtype))).encode())
                digest.update(value.view(torch.uint8).numpy().tobytes())
            return digest.hexdigest()
        metadata=dict(format_version=1,weight_sha256=fingerprint(weights),target_sha256=fingerprint([target]),
                      depth=len(weights),width=target.shape[1],parameter_count=n,p_max=p_max,
                      new_task_samples=count,trace_samples=trace_samples,batch_size=batch_size,
                      sampling_seed=seed,coefficient=coefficient,frozen_head=frozen_head,
                      mode='expected_new_task' if updates is None else 'concrete_new_task',
                      form_convention='derivatives without 1/p!',
                      alignment_definition='E_task[form|W] / (E_sphere[form|W] * E_task[norm^p|W])',
                      mean_task_alignment_definition='E_task[form / (E_sphere[form|W] * norm^p) | W]',
                      source=record_metadata or {})
        record_path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(metadata=metadata,measurements=result,
                        new_task_forms=actual.cpu(),gradient_squared_norms=norms.cpu(),
                        sphere_forms=sphere.cpu(),
                        task_alignments={p:values.cpu() for p,values in task_alignments.items()}),record_path)
        record_path.with_suffix('.json').write_text(json.dumps(dict(metadata=metadata,measurements=result),indent=2))
    return result


class HigherOrderAlignmentRecordedFinetune(_DLNFinetune):
    """Record measured and estimated higher-order alignment after the first update.

    ``average_new_tasks`` fixes the old task/weights and averages gradients over
    ``new_task_samples`` independent Haar rotations. Otherwise the concrete
    optimizer displacement is measured. Sphere probes use ``trace_max_steps``
    samples, batched by ``trace_batch_size``. All expectations remain signed.

    Legacy trace_min_steps and trace_tol options remain accepted; this DLN
    implementation uses a fixed number of sphere probes. Data-subset losses
    and absolute traces are unsupported because they change the signed
    full-loss quantity estimated here. Frozen-head measurements are available,
    but the full-network theoretical estimate is omitted in that case.
    """

    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False,
                pass_classifier=False, num_class=None, hidden_layers_only=False,
                binomial_args=None,
                p_max=10,
                trace_max_steps=512,
                trace_min_steps=100,
                trace_batch_size=32,
                trace_tol=1e-3,
                trace_absolute=False,
                trace_include_factorial=True,
                use_data_subset=False,
                data_batch_size: Optional[int] = 1024,
                frozen_head=False,
                average_new_tasks=False,
                new_task_samples=512,
                higher_order_seed=0,
                theory_rank=None,
                measurement_dir=None,
    **kwargs):
        super().__init__(backbone, feat_dim, identical_classifier_initialization,
                         pass_classifier, num_class, hidden_layers_only,
                         binomial_args, **kwargs)
        if not isinstance(p_max, int) or isinstance(p_max, bool) or p_max < 1:
            raise ValueError("p_max must be positive")
        if not isinstance(trace_max_steps, int) or trace_max_steps < 1:
            raise ValueError("trace_max_steps must be a positive integer")
        if not isinstance(trace_min_steps, int) or not 1 <= trace_min_steps <= trace_max_steps:
            raise ValueError("trace_min_steps must satisfy 1 <= trace_min_steps <= trace_max_steps")
        if not isinstance(trace_batch_size, int) or trace_batch_size < 1:
            raise ValueError("trace_batch_size must be a positive integer")
        if trace_tol < 0:
            raise ValueError("trace_tol must be non-negative")
        if not isinstance(use_data_subset, bool):
            raise TypeError("use_data_subset must be a bool")
        if data_batch_size is not None and (
            not isinstance(data_batch_size, int) or isinstance(data_batch_size, bool)
            or data_batch_size < 1
        ):
            raise ValueError("data_batch_size must be a positive integer or None")
        self.p_max = p_max
        self.trace_max_steps = trace_max_steps
        self.trace_min_steps = trace_min_steps
        self.trace_batch_size = trace_batch_size
        self.trace_tol = trace_tol
        self.trace_absolute = trace_absolute
        self.trace_include_factorial = trace_include_factorial
        self.use_data_subset = use_data_subset
        self.data_batch_size = data_batch_size

        self.frozen_head = frozen_head
        self.average_new_tasks = bool(average_new_tasks)
        self.new_task_samples = int(new_task_samples)
        self.higher_order_seed = int(higher_order_seed)
        self.theory_rank = theory_rank
        self.measurement_dir = measurement_dir
        # Injected by Trainer after construction.  Keeping the logger behind
        # AvoidDeepCopy prevents deepcopy(model) from copying the Comet
        # experiment object itself.
        self._experiment = None

        self._reference_weights: Optional[list[Tensor]] = None
        self._reference_phi: Optional[Tensor] = None
        self._reference_loader = None
        self._reference_batch: Optional[tuple[Tensor, Tensor]] = None
        self._reference_loss_scale = 1.0
        self._reference_task_idx: Optional[int] = None
        self._recorded_task_idx: Optional[int] = None

    def set_experiment(self, experiment) -> None:
        """Provide an experiment logger used for higher-order diagnostics.

        The logger is optional so this model remains usable outside Trainer.
        ``AvoidDeepCopy`` is applied here as well as at the Trainer call site
        to keep the method safe for external callers.
        """
        self._experiment = (
            experiment if isinstance(experiment, AvoidDeepCopy)
            else AvoidDeepCopy(experiment)
        ) if experiment is not None else None

    @staticmethod
    def _phi_from_loader(train_loader) -> Optional[Tensor]:
        """Get an equivalent target matrix when the loader exposes one."""
        try:
            phi = train_loader.get_Phi()
        except (AttributeError, RuntimeError, TypeError):
            return None
        return phi.detach() if isinstance(phi, Tensor) else None

    def _loss_for_weights(self, phi: Tensor, scale: float = 1.0):
        def loss_fn(weights: list[Tensor]) -> Tensor:
            if not weights:
                raise ValueError("at least one weight is required")
            product = self._weights_product(weights)
            return scale * (phi - product).square().sum()
        return loss_fn

    @staticmethod
    def _weights_product(weights: list[Tensor]) -> Tensor:
        if not weights:
            raise ValueError("at least one weight is required")
        # Match the actual DLN forward path: input is multiplied by W1.T,
        # then by W2.T, and so on.  ``multi_dot`` may choose a different
        # parenthesization, which changes float32 rounding for deep products.
        product = weights[0]
        for weight in weights[1:]:
            product = weight @ product
        return product

    def _batch_from_loader(self, train_loader, output_dim: int) -> Optional[tuple[Tensor, Tensor]]:
        """Cache one old-task batch in the DLN's matrix convention.

        ``TaskDataLoader`` supplies ``regression`` targets after whitening.  For
        an unwhitened classification loader, construct the same one-hot target
        used by ``MSEClassificationLoss``.  The loader is only iterated once;
        the resulting tensors are detached so higher-order graphs contain only
        the model weights.
        """
        loader = train_loader.content if isinstance(train_loader, AvoidDeepCopy) else train_loader
        try:
            batch = next(iter(loader))
        except (StopIteration, TypeError, RuntimeError):
            return None
        if not isinstance(batch, dict) or "image" not in batch:
            return None
        images = batch["image"]
        if not isinstance(images, Tensor):
            return None
        x = images.flatten(1)
        targets = batch.get("regression")
        if targets is None:
            labels = batch.get("label")
            if labels is None:
                return None
            targets = torch.nn.functional.one_hot(labels.long(), num_classes=output_dim).to(x)
        if not isinstance(targets, Tensor) or targets.ndim != 2:
            return None
        if targets.shape[0] != x.shape[0]:
            return None
        if self.data_batch_size is not None and x.shape[0] > self.data_batch_size:
            indices = torch.randperm(x.shape[0], device=x.device)[:self.data_batch_size]
            x, targets = x[indices], targets[indices]
        return x.detach().clone(), targets.detach().clone()

    @staticmethod
    def _loss_for_batch(batch: tuple[Tensor, Tensor]):
        x, targets = batch

        def loss_fn(weights: list[Tensor]) -> Tensor:
            product = HigherOrderAlignmentRecordedFinetune._weights_product(weights)
            model_x = x.to(device=product.device, dtype=product.dtype)
            model_targets = targets.to(device=product.device, dtype=product.dtype)
            predictions = model_x @ product.mT
            if predictions.shape != model_targets.shape:
                raise ValueError(
                    "DLN batch target shape does not match the product output: "
                    f"{tuple(predictions.shape)} vs {tuple(model_targets.shape)}"
                )
            return (model_targets - predictions).square().mean()

        return loss_fn

    @torch.no_grad()
    def _cache_reference(self, task_idx: int, train_loader) -> None:
        try:
            weights = self.get_weights(task_idx)
        except (IndexError, AttributeError):
            return
        phi = self._phi_from_loader(train_loader)
        reference_batch = (
            self._batch_from_loader(train_loader, weights[-1].shape[0])
            if self.use_data_subset else None
        )
        if (phi is None and reference_batch is None) or len(weights) == 0:
            print(f"[higher-orders] task {task_idx}: no usable reference loss; skipping")
            return
        self._reference_weights = [weight.detach().clone() for weight in weights]
        self._reference_phi = (
            phi.to(device=self._reference_weights[0].device,
                   dtype=self._reference_weights[0].dtype)
            if phi is not None else None
        )
        self._reference_loader = AvoidDeepCopy(train_loader)
        self._reference_batch = reference_batch
        self._reference_loss_scale = 1.0
        whitener = getattr(train_loader, "whitener", None)
        if phi is not None and whitener is not None and hasattr(whitener, "average_norm"):
            sample_count = len(getattr(train_loader, "dataset", []))
            if sample_count > 0:
                self._reference_loss_scale = float(whitener.average_norm) ** 2 / sample_count / phi.shape[0]
        self._reference_task_idx = task_idx
        reference_shape = tuple(phi.shape) if phi is not None else None
        batch_shape = tuple(reference_batch[0].shape) if reference_batch is not None else None
        print(f"[higher-orders] cached task {task_idx} reference: "
              f"{len(weights)} weights, Phi shape={reference_shape}, "
              f"batch shape={batch_shape}, loss scale={self._reference_loss_scale:g}")

    @torch.no_grad()
    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        result = super().before_task(task_idx, buffer, train_loader, test_loaders)
        # The old classifier remains the reference on the first incremental
        # task; its update is intentionally represented by None below.
        if task_idx > 0 and self._reference_weights is not None:
            self._recorded_task_idx = None
        return result

    def _updates_for_reference(self) -> list[Optional[Tensor]]:
        current_weights = self.get_weights(self.task_idx)
        if self._reference_weights is None:
            raise RuntimeError("reference weights have not been cached")
        if len(current_weights) != len(self._reference_weights):
            raise RuntimeError(
                "current and reference DLN have different numbers of weights: "
                f"{len(current_weights)} vs {len(self._reference_weights)}"
            )
        updates: list[Optional[Tensor]] = []
        # ``OptimizerWithUpdate`` keeps p.data at the beginning of the
        # current optimizer step and stores only the pending step in
        # p.update.  The old-task Hessian must receive the total displacement
        # from the cached reference point, including all already applied steps.
        if self.frozen_head:
            for weight, reference in zip(current_weights[:-1], self._reference_weights[:-1]):
                update = getattr(weight, "update", None)
                # Parameters without a gradient are valid zero directions.  This
                # occurs for frozen layers and for parameters unused by a batch.
                if isinstance(update, Tensor):
                    update = update.detach()
                else:
                    update = 0
                displacement = weight.detach() + update - reference
                updates.append(displacement.clone().detach())
            return updates + [None]
        else:
            for weight, reference in zip(current_weights, self._reference_weights):
                update = getattr(weight, "update", None)
                # Parameters without a gradient are valid zero directions.  This
                # occurs for frozen layers and for parameters unused by a batch.
                if isinstance(update, Tensor):
                    update = update.detach()
                else:
                    update = 0
                displacement = weight.detach() + update - reference
                updates.append(displacement.clone().detach())
            return updates

    @torch.no_grad()
    def _print_higher_order_statistics(self) -> None:
        if self._reference_weights is None or self._reference_phi is None:
            return
        if self.use_data_subset or self.trace_absolute:
            raise ValueError("Higher-order DLN estimates require the signed full whitened loss")
        weights, target = self._reference_weights, self._reference_phi
        configured_rank = int(self._reference_loader.task_config.rank)
        updates = None if self.average_new_tasks else self._updates_for_reference()
        coefficient = 2*self._reference_loss_scale
        directory=Path(self.measurement_dir) if self.measurement_dir else None
        measured = measure_higher_order_alignment(
            weights,target,self.p_max,updates=updates,new_task_samples=self.new_task_samples,
            trace_samples=self.trace_max_steps,batch_size=self.trace_batch_size,
            coefficient=coefficient,seed=self.higher_order_seed,frozen_head=self.frozen_head,
            record_path=directory/f'task_{self.task_idx}.pt' if directory else None,
            record_metadata=dict(configured_rank=configured_rank,old_task=self._reference_task_idx,
                                 uniform_phi=bool(getattr(self._reference_loader.task_config, 'uniform_phi', False)),
                                 new_task=self.task_idx,
                                 old_checkpoint=str(directory.parent/'old_checkpoint.pt') if directory else None))
        singular = torch.linalg.svdvals(self._weights_product(weights)).double()
        effective_rank = float(singular.sum().square()/singular.square().sum())
        if self.theory_rank is not None and self.theory_rank != configured_rank:
            raise ValueError('The theoretical rank must equal the configured task rank')
        rank = configured_rank
        sigma = float((singular.square().sum()/rank).sqrt())
        mode = "expected_new_task" if self.average_new_tasks else "concrete_new_task"
        metrics = dict(rank=rank,product_effective_rank=effective_rank,sigma=sigma,
                       uniform_phi=bool(getattr(self._reference_loader.task_config, 'uniform_phi', False)),
                       depth=len(weights),width=weights[0].shape[1],
                       original_whitener=type(self._reference_loader.whitener).__name__=='Whitener',
                       trace_samples=self.trace_max_steps,
                       new_task_samples=self.new_task_samples if self.average_new_tasks else 1)
        # Separate the fixed target spectrum from the trained factors' low rank.
        target_singular = torch.linalg.svdvals(target).double()
        principal = target_singular[:configured_rank]
        metrics.update(configured_rank=configured_rank,
                       target_singular_cv=float(principal.std(unbiased=False)/principal.mean()),
                       target_effective_rank=float(target_singular.sum().square()/target_singular.square().sum()),
                       product_target_relative_error=float((self._weights_product(weights)-target).norm()/target.norm()))
        for i, value in enumerate(principal):
            metrics[f'target_singular_{i}'] = float(value)
        for i, weight in enumerate(weights):
            spectrum = torch.linalg.svdvals(weight).double()
            metrics[f'layer_{i}_tail_energy'] = float(spectrum[configured_rank:].square().sum()/spectrum.square().sum())
        metrics['max_layer_tail_energy'] = max(metrics[f'layer_{i}_tail_energy'] for i in range(len(weights)))
        metrics['layer_energy_over_ideal'] = sum(float(w.square().sum()) for w in weights)/(len(weights)*rank*sigma**(2/len(weights)))
        for p,values in measured.items():
            from math import factorial
            form_scale = 1/factorial(p) if self.trace_include_factorial else 1.
            for key in ('numerator','numerator_se','sphere_trace','sphere_trace_se',
                        'gaussian_trace','gaussian_trace_se'):
                values[key] *= form_scale
            for key,value in values.items():
                metrics[f"order_{p}_{key}"] = value
            # Both norms and directional forms below refer to gradients in
            # expectation mode. A concrete optimizer step has its own scale,
            # but its normalized alignment is invariant to that common scale.
            if not self.frozen_head and all(w.shape==target.shape for w in weights):
                prediction = higher_order_estimate(p,len(weights),target.shape[1],rank,sigma,coefficient)
                metrics[f"order_{p}_estimated_alignment"] = prediction['alignment']
                if self.average_new_tasks:
                    for key in ('numerator','norm_moment','sphere_trace','gaussian_trace'):
                        metrics[f"order_{p}_estimated_{key}"] = prediction[key]*(1. if key=='norm_moment' else form_scale)
            print(f"[higher-orders] {mode} p={p}: {values}")
        if self._experiment is not None:
            self._experiment.log_metrics(metrics,prefix=f"higher_order/task_{self.task_idx}/{mode}")

    @torch.no_grad()
    def after_update(self):
        super_after_update = getattr(super(), "after_update", None)
        if super_after_update is not None:
            super_after_update()
        if self.task_idx <= 0 or self._reference_task_idx is None:
            return
        if self._recorded_task_idx == self.task_idx:
            return
        self._print_higher_order_statistics()
        self._recorded_task_idx = self.task_idx

    @torch.no_grad()
    def after_task(self, task_idx, buffer, train_loader, test_loaders):
        # Cache each completed task so the next task is compared with the
        # immediately preceding reference model and its matching Phi.
        self._cache_reference(task_idx, train_loader)
        parent_after_task = getattr(super(), "after_task", None)
        if parent_after_task is not None:
            return parent_after_task(task_idx, buffer, train_loader, test_loaders)


# A shorter alias is useful in configuration files.
HigherOrders = HigherOrderAlignmentRecordedFinetune
