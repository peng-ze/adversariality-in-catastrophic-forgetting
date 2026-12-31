import torch
from torch import nn, Tensor
from .finetune import Finetune
from ..data.dataset import TaskDataLoader, Whitener
from ..utils import AvoidDeepCopy
from .frozen_gradient import frozen_gradient_hvp
from .dln_graph import regression_loss, product
from .dln_constraints import MODES, old_bases, project

class _DLNFinetune(Finetune):
    def __init__(self, *args, full_batch=0, update_constraint="none", constraint_start_step=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_batch = bool(full_batch)
        if update_constraint not in MODES or int(constraint_start_step) < 0:
            raise ValueError('Invalid DLN constraint or starting step')
        self.update_constraint = update_constraint
        self.constraint_start_step = int(constraint_start_step)
        self._constraint_updates = 0
        self.constraint_bases = None

    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        ret = super().before_task(task_idx, buffer, train_loader, test_loaders)
        if task_idx > 0 and self.update_constraint != 'none':
            self.constraint_bases = old_bases(self.get_weights(task_idx))
            self._constraint_updates = 0
        if task_idx > 0 and self.full_batch:
            assert train_loader.whitener is not None
            self.matrix_target = train_loader.get_effective_Phi()
            self.matrix_coefficient = float(2 * train_loader.whitener.average_norm.square() /
                                            (len(train_loader.dataset) * self.matrix_target.shape[0]))
        return ret

    def observe(self, data, task_id=None):
        if self.task_idx == 0 or not self.full_batch:
            return super().observe(data, task_id)
        # Exact full-batch MSE, using the original matrix loss; batches only supply accuracy diagnostics.
        weights = self.get_weights(self.task_idx)
        loss = regression_loss(weights, self.matrix_target, self.matrix_coefficient)
        with torch.no_grad():
            logits = data['image'].to(weights[0]).flatten(1) @ product(weights).mT
            prediction = logits.argmax(1)
            accuracy = float((prediction == data['label'].to(prediction.device)).float().mean())
        return prediction, accuracy, loss, logits

    @torch.no_grad()
    def after_update(self):
        if self.task_idx == 0 or self.update_constraint == 'none':
            return
        self._constraint_updates += 1
        if self._constraint_updates <= self.constraint_start_step:
            return
        weights = self.get_weights(self.task_idx)
        updates = project([w.update for w in weights], self.constraint_bases, self.update_constraint)
        for w, update in zip(weights, updates):
            w.update = update

    def get_weights(self, task_idx:int=-1):
        backbone_weights: list[nn.Parameter] = [m.weight for m in self.backbone.modules() if isinstance(m, nn.Linear)]
        classifier_weight: nn.Parameter = self.classifiers[task_idx].weight
        return backbone_weights + [classifier_weight]


class PrincipalSpaceOnly(_DLNFinetune):
    """
        仅在新任务训练期间，利用新任务训练前初始权重确定每个权重的主成分方向，使当前新任务的后续更新仅在输入和输出侧的主成分方向中更新：
        设 U0, V0 分别是新任务初始权重 W0 的奇异向量分解中主成分对应的奇异向量矩阵，那么新任务更新被过滤为
            (U0 U0^T) Gi (V0 V0^T)
        对于第一个任务（旧任务），该功能应当关闭，过滤只从第二个任务开始
    """
    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False, pass_classifier=False, num_class=None, hidden_layers_only=False, binomial_args = None, threshold: float=0.95, principal_start_step: int=0, **kwargs):
        super().__init__(backbone, feat_dim, identical_classifier_initialization, pass_classifier, num_class, hidden_layers_only, binomial_args, **kwargs)
        if self.update_constraint != 'none':
            raise ValueError('Use DLNFinetune for other update constraints; PrincipalSpaceOnly already enforces PP')
        self.threshold = threshold
        self.principal_start_step = int(principal_start_step)
        assert self.principal_start_step >= 0
        self._principal_updates = 0
        self._cached_task_idx = None
        self._cached_gradient_projectors: dict[nn.Parameter, tuple[Tensor, Tensor]] = None


    def _compute_gradient_projectors(self, weights: list[nn.Parameter]):
        stacked_weights = torch.stack(weights, dim=0)
        U, S, Vh = torch.linalg.svd(stacked_weights, full_matrices=False, driver='gesvd' if stacked_weights.is_cuda else None)
        S: Tensor; assert len(S.shape) == 2
        tail_S = S.square().flip(dims=(-1,)).cumsum(dim=-1).flip(dims=(-1,))
        tail_S_portion = tail_S / tail_S[:, 0].unsqueeze(dim=-1)
        reserved = ~(tail_S_portion <= min(self.threshold, 1 - self.threshold))
        U: Tensor; V: Tensor = Vh.mT

        reserved_U = U * reserved.unsqueeze(dim=-2)
        reserved_V = V * reserved.unsqueeze(dim=-2)
        left_projector = reserved_U @ reserved_U.mT
        right_projector = reserved_V @ reserved_V.mT

        return {
            w: (left_projector[i], right_projector[i]) for i, w in enumerate(weights)
        }

    @torch.no_grad()
    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        ret = super().before_task(task_idx, buffer, train_loader, test_loaders)
        if task_idx != 0 and self._cached_task_idx != task_idx:
            self._cached_gradient_projectors = self._compute_gradient_projectors(self.get_weights(task_idx))
            self._cached_task_idx = task_idx
            self._principal_updates = 0
        return ret

    def remove_non_principal_parts_(self, task_idx: int, weights: list[nn.Parameter]):
        assert task_idx >= 0, task_idx
        assert task_idx == self._cached_task_idx, (task_idx, self._cached_task_idx)
        for w in weights:
            assert hasattr(w, 'update') and w.update is not None
            w.update = self._cached_gradient_projectors[w][0] @ w.update @ self._cached_gradient_projectors[w][1]


    @torch.no_grad()
    def after_update(self):
        if self.task_idx == 0:
            return
        # Cache bases at task start even when projection begins after a GD prefix.
        self._principal_updates += 1
        if self._principal_updates <= self.principal_start_step:
            return
        weights = self.get_weights(task_idx=self.task_idx) 
        assert all(hasattr(w, 'update') for w in weights)
        self.remove_non_principal_parts_(self.task_idx, weights)




class SecondOrderApproximatedLossLandscape(_DLNFinetune):
    """
        在训练新任务时，使用新任务初始化那一刻的 loss landscape 的二阶近似替代完整的 loss landscape
    """
    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False, pass_classifier=False, num_class=None, hidden_layers_only=False, binomial_args = None, stable_quadratic=0, **kwargs):
        super().__init__(backbone, feat_dim, identical_classifier_initialization, pass_classifier, num_class, hidden_layers_only, binomial_args, **kwargs)

        self.stable_quadratic = bool(stable_quadratic)
        self.current_task_loader: TaskDataLoader = None
        self.new_task_initial_weights: list[nn.Parameter] = None
        self.Phi: Tensor = None
        self.average_norm = None
        self.n_sample: int = None
        self.grad_graph: list[Tensor] = None

    def _copy_weights(self, task_idx: int):
        weights = self.get_weights(task_idx)
        return [nn.Parameter(w.clone().detach(), requires_grad=True) for w in weights] # the copies should be fully independent from the originals. 

    @torch.enable_grad()
    def _get_graph_(self):
        for w in self.new_task_initial_weights:
            w.grad = None
        with torch.enable_grad():
            W_L_1: Tensor = torch.linalg.multi_dot(list(reversed(self.new_task_initial_weights)))
            loss = self.average_norm.square() / self.n_sample  * (self.Phi - W_L_1).square().sum() / self.Phi.shape[0]
            grads = torch.autograd.grad(loss, self.new_task_initial_weights, create_graph=True)
            return list(grads), loss.detach()



    @torch.no_grad()
    def before_task(self, task_idx, buffer, train_loader: TaskDataLoader, test_loaders):
        ret = super().before_task(task_idx, buffer, train_loader, test_loaders)
        assert task_idx == 0 or task_idx == 1, task_idx

        old_task_loader = self.current_task_loader
        self.current_task_loader = AvoidDeepCopy(train_loader)

        print(self.current_task_loader.random_rotator)
        if self.current_task_loader.random_rotator is not None:
            print(self.current_task_loader.random_rotator.activated, self.current_task_loader.random_rotator.strength, self.current_task_loader.random_rotator.patch_size)

        if task_idx != 0:
            self.new_task_initial_weights = self._copy_weights(task_idx)
            current_task_loader = self.current_task_loader.content
            assert isinstance(current_task_loader, TaskDataLoader)
            assert current_task_loader.whitener is not None
            Phi0 = current_task_loader.whitener.get_Phi() 


            assert current_task_loader.random_rotator is not None
            assert current_task_loader.random_rotator.patch_size is None or current_task_loader.random_rotator.patch_size ** 2 == Phi0.shape[-1], (current_task_loader.random_rotator.patch_size, Phi0.shape[-1])
            assert current_task_loader.random_rotator.strength == 1.0, current_task_loader.random_rotator.strength

            assert len(Phi0.shape) == 2, Phi0
            self.Phi = current_task_loader.get_effective_Phi()
            # self.Phi = - Phi0
            self.average_norm = current_task_loader.whitener.average_norm
            self.n_sample = len(current_task_loader.dataset)
            self.grad_graph, self.init_loss = self._get_graph_()
            if self.stable_quadratic:
                self.normalized_delta = [torch.zeros_like(w) for w in self.new_task_initial_weights]
                self.quadratic_forcing_scale = 1.
                self.quadratic_log_scale = 0.

            W_L_1 = torch.linalg.multi_dot(list(reversed(self.new_task_initial_weights)))
            print("Simulated old-task loss:", (Phi0 - W_L_1).norm().square() * self.average_norm**2 / self.n_sample / Phi0.shape[0]) 
            # oldPhi0 = old_task_loader.whitener.get_Phi()
            # print((oldPhi0 - W_L_1).norm().square() * old_task_loader.whitener.average_norm ** 2 / len(old_task_loader.dataset) / Phi0.shape[0])

        return ret

    def _initial_grads(self):
        return [g.detach() for g in self.grad_graph]

    @torch.enable_grad()
    def _grad_difference(self, param_diff: list[Tensor]) -> list[Tensor]:
        return frozen_gradient_hvp(self.grad_graph, self.new_task_initial_weights, param_diff)
    def _grads(self, param_diff: list[Tensor]):
        init_grads = self._initial_grads()
        grad_diff = self._grad_difference(param_diff)
        loss = sum((d*g).sum() for (d, g) in zip(param_diff, init_grads)) + sum((d * Hv).sum() for (d, Hv) in zip(param_diff, grad_diff)) / 2 + self.init_loss
        return [ig + dg.detach() for (ig, dg) in zip(init_grads, grad_diff)], loss


    @torch.no_grad()
    def after_backward(self):
        if self.task_idx == 0:
            return
        new_weights = self.get_weights(self.task_idx)
        differences = self.normalized_delta if self.stable_quadratic else [w1 - w0 for (w0, w1) in zip(self.new_task_initial_weights, new_weights)]
        if self.stable_quadratic:
            grads, loss = self._stable_gradient, self._stable_loss
        else:
            grads, loss = self._grads(differences)
        for nw, g in zip(new_weights, grads):
            assert nw.grad is not None
            nw.grad = g
        if not self.stable_quadratic:
            print("approx loss:", float(loss))


    def observe(self, data, task_id=None):
        if self.task_idx == 0 or not self.stable_quadratic:
            return super().observe(data, task_id)
        # The quadratic model is not evaluated by multiplying huge physical weights.
        # after_backward supplies its original exact frozen-graph gradient.
        weights = self.get_weights(self.task_idx)
        hd = self._grad_difference(self.normalized_delta)
        self._stable_gradient = [self.quadratic_forcing_scale*g.detach()+h for g,h in zip(self.grad_graph,hd)]
        self._stable_loss = self.quadratic_forcing_scale**2*self.init_loss + sum(
            self.quadratic_forcing_scale*(d*g.detach()).sum()+.5*(d*h).sum()
            for d,g,h in zip(self.normalized_delta,self.grad_graph,hd))
        # Attach the exact gradient while reporting the normalized quadratic loss.
        loss = self._stable_loss.detach() + sum(((w-w.detach())*g).sum() for w,g in zip(weights,self._stable_gradient))
        logits = weights[0].new_zeros((len(data['label']), weights[-1].shape[0]))
        return logits.argmax(1), 0., loss, logits

    @torch.no_grad()
    def after_update(self):
        if self.task_idx == 0:
            return
        weights = self.get_weights(self.task_idx)
        if self.stable_quadratic:
            # Plain GD only: retain increments that parameter subtraction would round away.
            for w, gradient in zip(weights, self._stable_gradient):
                w.update = -self.quadratic_step_lr * gradient
        # Apply the constraint BEFORE updating the normalized quadratic state.
        # From a zero displacement this implements delta <- delta - lr P(g0+H delta).
        super().after_update()
        if self.stable_quadratic:
            for w, delta in zip(weights, self.normalized_delta):
                delta.add_(w.update)

    @torch.no_grad()
    def after_step(self):
        if self.task_idx == 0 or not self.stable_quadratic:
            return
        size = sum(d.double().square().sum() for d in self.normalized_delta).sqrt().item()
        if size > 1e12:
            import math
            for delta in self.normalized_delta:
                delta.div_(size)
            self.quadratic_forcing_scale /= size
            self.quadratic_log_scale += math.log(size)
        for w, w0, delta in zip(self.get_weights(self.task_idx), self.new_task_initial_weights, self.normalized_delta):
            w.copy_(w0 + delta)

    def clone(self):
        # Gradient graphs are reusable operators, not model parameters to deep-copy.
        graph = self.grad_graph
        self.grad_graph = None
        try:
            return super().clone()
        finally:
            self.grad_graph = graph


DLNFinetune = _DLNFinetune
