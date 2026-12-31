import comet_ml
import torch
from torch import nn, Tensor
from reloading import reloading
from copy import deepcopy
from ..utils import get_taskwise_args
from .finetune import Finetune


class SpeedControl(Finetune):
    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False, pass_classifier=False, num_class=None, hidden_layers_only=False, epsilon: float=1.0, binomial_args = None, **kwargs):
        super().__init__(backbone, feat_dim, identical_classifier_initialization, pass_classifier, num_class, hidden_layers_only, binomial_args, **kwargs)
        self.epsilon = epsilon

    @torch.no_grad()
    def _process_grad(self, weight: Tensor):
        if weight.grad is None:
            return


        U, sigma, V = torch.svd(weight)
        sigma = sigma.clamp(min=self.epsilon)

        grad = weight.grad
        rotated_grad = U.T @ grad @ V

        unormalized_Phi2 = rotated_grad  / sigma.unsqueeze(dim=1)
        Phi2 = unormalized_Phi2 / unormalized_Phi2.norm()
        Phi1 = Phi2 / sigma.unsqueeze(dim=1)
        Phi = U @ Phi1 @ V.T

        length = unormalized_Phi2.norm() 

        weight.grad = Phi * length

    def after_backward(self, *args, **kwargs):
        if self.task_idx <= 0:
            return
        for m in self.modules():
            if isinstance(m, nn.Linear):
                self._process_grad(m.weight)