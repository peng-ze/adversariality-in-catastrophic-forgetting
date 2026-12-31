import comet_ml
import torch
from torch import nn, Tensor
from reloading import reloading
from copy import deepcopy
from ..utils import get_taskwise_args
from .finetune import Finetune

def effective_rank_for_asymmetric(X: Tensor):
    A = torch.matmul(X.T.conj(), X)
    trace_A = torch.linalg.matrix_norm(A, ord='nuc')
    trace_AA = torch.trace(torch.matmul(A.T.conj(), A))
    return ((trace_A ** 2) / trace_AA).real


class SpectralFreezing(Finetune):
    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False, pass_classifier=False, num_class=None, hidden_layers_only=False, binomial_args = None, **kwargs):
        super().__init__(backbone, feat_dim, identical_classifier_initialization, pass_classifier, num_class, hidden_layers_only, binomial_args, **kwargs)
        self.last_weights: list[Tensor] = None

    def _get_weights(self, task_idx:int=None):
        if task_idx is None:
            task_idx = self.task_idx

        weights = [m.weight for m in self.backbone.modules() if isinstance(m, nn.Linear)]
        weights.append(self.classifiers[task_idx].weight)

        return weights
    
    def _product(self, weight: list[Tensor]):
        if len(weight) == 0:
            return None
        if len(weight) == 1:
            return weight[0]
        else:
            return torch.linalg.multi_dot(list(reversed(weight)))


    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        super().before_task(task_idx, buffer, train_loader, test_loaders)

        if task_idx <= 0:
            return

        weights = self._get_weights(task_idx=task_idx-1)

        self.last_weights = [w.data.clone().detach() for w in weights]

    def inference(self, data):
        self.current_inference_task = None
        return super().inference(data)

    def forward(self, x):
        self.current_inference_task = None
        return super().forward(x)

    @torch.no_grad()
    def after_backward(self, *args, **kwargs):
        if self.task_idx <= 0:
            return

        last_weights = self.last_weights
        last_W = self._product(last_weights)
        last_erank = int(effective_rank_for_asymmetric(last_W).ceil())
        print("Last Effective Rank:", last_erank)
        _, s, _ = torch.svd(last_W)
        print(s)

        for i, (w, last_w) in enumerate(zip(self._get_weights(), last_weights)):
            prefix = self._product(last_weights[:i])
            suffix = self._product(last_weights[i+1:])
            if prefix is None and suffix is None:
                U, s, V = torch.svd(last_w)
                critical_subspace = V[:, :int(last_erank)]
                w.grad = w.grad -  w.grad @ critical_subspace @ critical_subspace.T
            elif suffix is None or (prefix is not None and effective_rank_for_asymmetric(prefix) < effective_rank_for_asymmetric(suffix)):
                U, s, V = torch.svd(prefix)
                critical_subspace = U[:, :int(last_erank)]
                w.grad = w.grad - w.grad @ critical_subspace @ critical_subspace.T
            else:
                U, s, V = torch.svd(suffix)
                critical_subspace = V[:, :int(last_erank)]
                w.grad = w.grad - critical_subspace @ critical_subspace.T @ w.grad
        



            

        