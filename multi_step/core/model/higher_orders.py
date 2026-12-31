"""Models that print higher-order directional alignment statistics.

The class in this module deliberately keeps experiment output on stdout for
now.  The statistics can later be routed through the experiment logger
without changing the training hooks.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor

from .alignment_change import _DLNFinetune
from ..utils import AvoidDeepCopy


class HigherOrderAlignmentRecordedFinetune(_DLNFinetune):
    """Finetune while printing higher-order alignment after the first update.

    Extra keyword arguments accepted by the constructor are intentionally
    configuration-friendly: ``p_max`` (or ``higher_order_p_max``),
    ``trace_max_steps``, ``trace_min_steps``, ``trace_batch_size`` and
    ``trace_tol``.  Set ``use_data_subset=True`` to build the reference loss
    from one sampled old-task training batch; ``data_batch_size`` optionally
    limits that batch.  The classifier factory passes unknown classifier
    options through ``kwargs``, so this class remains drop-in compatible with
    :class:`Finetune`.
    """

    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False,
                pass_classifier=False, num_class=None, hidden_layers_only=False,
                binomial_args=None,
                p_max=10,
                trace_max_steps=400,
                trace_min_steps=100,
                trace_batch_size=32,
                trace_tol=1e-3,
                trace_absolute=False,
                trace_include_factorial=True,
                use_data_subset=False,
                data_batch_size: Optional[int] = 1024,
                frozen_head=False,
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

    def expected_gradient_norm(self, weights: list[Tensor]):
        product = self._weights_product(weights)
        

    @torch.no_grad()
    def _print_higher_order_statistics(self) -> None:
        # Import lazily because hessian.py imports the model package itself.
        from ..hessian import HigherOrderDerivatives

        if self._reference_weights is None:
            return
        updates = self._updates_for_reference()
        if not any(update is not None and bool(torch.any(update != 0)) for update in updates):
            print("[higher-orders] zero update; no alignment statistics")
            return
        if self.use_data_subset and self._reference_batch is not None:
            loss_fn = self._loss_for_batch(self._reference_batch)
            loss_source = "old-task data subset"
        elif self._reference_phi is not None:
            loss_fn = self._loss_for_weights(self._reference_phi, self._reference_loss_scale)
            loss_source = "Phi"
        else:
            return
        derivative = HigherOrderDerivatives(self._reference_weights, loss_fn)
        with torch.enable_grad():
            forms = derivative.compute(updates, self.p_max, self.trace_include_factorial)
            traces = derivative.generalized_traces(
                self.p_max,
                mask=(([True] * (len(updates)-1)) + [False] if self.frozen_head else [True] * len(updates)), 
                max_steps=self.trace_max_steps,
                min_steps=min(self.trace_min_steps, self.trace_max_steps),
                batch_size=self.trace_batch_size,
                tol=self.trace_tol,
                absolute=self.trace_absolute,
                include_factorial=self.trace_include_factorial,
            )
        update_norm = torch.sqrt(sum(
            update.square().sum() for update in updates if update is not None
        ))
        print(f"[higher-orders] loss source: {loss_source}")
        print("[higher-orders] forms:", [float(value[0]) for value in forms])
        print("[higher-orders] generalized traces:", [float(value) for value in traces])
        print("[higher-orders] update norm:", float(update_norm))
        for order in range(1, self.p_max + 1):
            denominator = traces[order] * update_norm.pow(order)
            alignment = forms[order][0] / denominator if bool(denominator != 0) else torch.nan
            print(f"[higher-orders] order {order} alignment: {float(alignment)}, actual: {float(forms[order][0])}, random: {denominator}")

        # Keep stdout diagnostics above, but also expose all quantities needed
        # to reproduce the alignment in Comet.  One scalar is logged per order
        # so the resulting curves can be compared across tasks/steps.
        def erank(matrix: torch.Tensor):
            return torch.linalg.matrix_norm(matrix, ord='nuc').square() / matrix.square().sum() 
        if self._experiment is not None:
            metrics = {
                "update_norm": float(update_norm),
                "loss_source": loss_source,
                'old_task_weight_erank_mean': sum([float(erank(w)) for w in self._reference_weights]) / len(self._reference_weights),
                'old_task_weight_erank_max': max([float(erank(w)) for w in self._reference_weights]),
                'old_task_weight_erank_min': min([float(erank(w)) for w in self._reference_weights]),
                'old_task_product_erank': float(erank(self._weights_product(self._reference_weights))), 
            }
            for order in range(1, self.p_max + 1):
                denominator = traces[order] * update_norm.pow(order)
                alignment = forms[order][0] / denominator if bool(denominator != 0) else torch.nan
                metrics[f"order_{order}_numerator"] = float(forms[order][0])
                metrics[f"order_{order}_denominator"] = float(denominator)
                metrics[f"order_{order}_alignment"] = float(alignment)
                metrics[f"order_{order}_trace"] = float(traces[order])
            # Comet metrics must be numeric; keep the source in the prefix
            # rather than passing a string-valued metric.
            self._experiment.log_metrics(
                {key: value for key, value in metrics.items() if key != "loss_source"},
                prefix=f"higher_order/task_{self.task_idx}/{loss_source.replace(' ', '_')}",
            )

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
