import torch
from torch import nn, Tensor
from dual_linear import SelfAwareLinearLayer, effective_rank_for_asymmetric

class NullspaceAwareLinear(SelfAwareLinearLayer):
    
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.uncentered_covariance: Tensor = None
        self.null_space: Tensor = None

    def known_rank(self) -> dict[str, Tensor]:
        return {
            'effective': effective_rank_for_asymmetric(self.uncentered_covariance),
        }
