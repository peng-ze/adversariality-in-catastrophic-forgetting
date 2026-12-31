import comet_ml
import torch
from torch import nn, Tensor
from reloading import reloading
from copy import deepcopy
from ..utils import get_taskwise_args
from .finetune import Finetune
from enum import Enum
from .spectral_freezing import effective_rank_for_asymmetric
from collections import deque

class SelfAwareLinearLayer(nn.Module):
    def known_rank(self) -> dict[str, Tensor]:
        raise NotImplementedError("This method should be implemented in subclasses")

    def unit_(self):
        raise NotImplementedError("This method should be implemented in subclasses")

def inconsistency(a: Tensor, b: Tensor):
    delta = a - b
    return (delta.norm(dim=-1).square() / torch.max(a.norm(dim=-1), b.norm(dim=-1)).square()).mean()

class FeaturePool(deque):
    def effective_rank(self):
        if len(self) == 0:
            return None
        return effective_rank_for_asymmetric(torch.cat(list(self), dim=0))

class DualLinear(SelfAwareLinearLayer):
    class ForwardType(Enum):
        LOWER = 'lower'
        UPPER = 'upper'
        RANDOM = 'random'
        AVERAGE = 'average'
    def __init__(self, in_features, out_features, bias = True, forward_type: ForwardType=ForwardType.RANDOM, device=None, dtype=None):
        super().__init__()
        self.lower = nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)
        self.upper = nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)
        self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=dtype)) if bias else None
        self.pull_up = nn.Identity()

        self.forward_type = forward_type 
        self.inconsistency_loss: Tensor = None
        self.pool = FeaturePool(maxlen=1000) 

    @torch.no_grad()
    def unit_(self):
        self.lower.weight.data.copy_(torch.eye(self.lower.in_features, device=self.lower.weight.device, dtype=self.lower.weight.dtype))
        self.upper.weight.data.zero_()
        if self.bias is not None:
            self.bias.data.zero_()
        if hasattr(self, 'pool'):
            self.pool.clear()



    def forward(self, x: Tensor):
        upper_z = self.upper(x) + self.pull_up(x)
        lower_z = self.lower(x)
        self.inconsistency_loss = inconsistency(upper_z, lower_z)
        

        if self.forward_type == self.ForwardType.RANDOM:
            k = torch.rand_like(upper_z)
            z = k * upper_z + (1 - k) * lower_z
        elif self.forward_type == self.ForwardType.AVERAGE:
            z = (upper_z + lower_z) / 2
        elif self.forward_type == self.ForwardType.LOWER:
            z = lower_z
        elif self.forward_type == self.ForwardType.UPPER:
            z = upper_z
        
        if self.bias is not None:
            z = z + self.bias

        if hasattr(self, 'pool') and self.pool is not None:
            self.pool.append(x)
        
        return z

    @classmethod
    def from_linear(cls, linear: nn.Linear, forward_type: ForwardType=ForwardType.RANDOM):
        res = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            forward_type=forward_type,
            device=linear.weight.device,
            dtype=linear.weight.dtype
        )

        with torch.no_grad():
            res.lower.weight.data.copy_(linear.weight.data)
            if linear.bias is not None:
                res.lower.bias.data.copy_(linear.bias.data)
            res.upper.weight.data.copy_(linear.weight.data - torch.eye(linear.in_features, device=linear.weight.device, dtype=linear.weight.dtype))
        return res

    @torch.no_grad()
    def known_rank(self):
        lower = self.lower.weight.data
        upper = self.upper.weight.data + torch.eye(self.lower.in_features, device=lower.device, dtype=lower.dtype)


        null_space = upper - lower
        signal_space = torch.eye(self.lower.in_features, device=lower.device, dtype=lower.dtype) - null_space
        erank = effective_rank_for_asymmetric(signal_space) 
        return {
            'difference': erank,
            'rank': lower.shape[0] - (effective_rank_for_asymmetric(upper) - effective_rank_for_asymmetric(lower)),
            'ground_truth': self.pool.effective_rank(),
            'lower': effective_rank_for_asymmetric(lower),
            'upper': effective_rank_for_asymmetric(upper),
        }
    
class ComplexLinear(SelfAwareLinearLayer):
    def __init__(self, in_features, out_features, bias=False, device=None, dtype=None, **kwargs):
        super().__init__()
        self.encoder = nn.Linear(in_features, out_features, bias=False, device=device, dtype=torch.complex64)
        self.decoder = nn.Linear(out_features, in_features, bias=False, device=device, dtype=torch.complex64)
        self.decoder_skip = nn.Identity()


        self.inconsistency_loss: Tensor = None
        self.pool = FeaturePool(maxlen=1000) 

    def unit_(self):
        self.encoder.weight.data.copy_(torch.eye(self.encoder.in_features, device=self.encoder.weight.device, dtype=self.encoder.weight.dtype) * (1 + 1j))
        self.decoder.weight.data.zero_()
        if self.encoder.bias is not None:
            self.encoder.bias.data.zero_()
        if self.decoder.bias is not None:
            self.decoder.bias.data.zero_()
    def forward(self, x: Tensor):
        z: Tensor = self.encoder(x.type(torch.complex64))

        reconstructed_x = self.decoder(z) + self.decoder_skip(z)
        self.inconsistency_loss = inconsistency(reconstructed_x, x)


        self.pool.append(x)

        return z.real.type(x.dtype)

    @torch.no_grad()
    def known_rank(self):
        return {
            'ground_truth': self.pool.effective_rank(),
            'estimated': effective_rank_for_asymmetric(self.encoder.weight),
            'real_only': effective_rank_for_asymmetric(self.encoder.weight.real),
            'imaginary_only': effective_rank_for_asymmetric(self.encoder.weight.imag) 
        }
        




class TripleLinear(SelfAwareLinearLayer):
    DEFAULT_SELF_AWARE_LINEAR_TYPE = ComplexLinear 
    def __init__(self, linear: nn.Linear, self_aware_linear: SelfAwareLinearLayer):
        super().__init__()
        self.linear = linear
        self.self_aware_linear = self_aware_linear

    @property
    def inconsistency_loss(self):
        return self.self_aware_linear.inconsistency_loss

    @inconsistency_loss.setter
    def inconsistency_loss(self, value: Tensor):
        self.self_aware_linear.inconsistency_loss = value

    @torch.no_grad()
    def unit_(self):
        self.self_aware_linear.unit_()
        self.linear.weight.data.copy_(torch.eye(self.self_aware_linear.in_features, device=self.linear.weight.device, dtype=self.linear.weight.dtype))
        if self.linear.bias is not None:
            self.linear.bias.data.zero_()

    def known_rank(self):
        return self.self_aware_linear.known_rank() 
    def forward(self, x: Tensor):
        return self.linear(self.self_aware_linear(x))

    @classmethod
    def new(cls, in_features, out_features, bias=True, type=None, forward_type = DualLinear.ForwardType.RANDOM, device=None, dtype=None):

        if type is None:
            type = cls.DEFAULT_SELF_AWARE_LINEAR_TYPE

        linear = nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self_aware_linear = type(in_features, in_features, bias=False, forward_type=forward_type, device=device, dtype=dtype) 
        self_aware_linear.unit_()

        return cls(linear, self_aware_linear)
        
    @classmethod
    def from_linear(cls, linear: nn.Linear, type=None, forward_type = DualLinear.ForwardType.RANDOM, clone=False):
        if type is None:
            type = cls.DEFAULT_SELF_AWARE_LINEAR_TYPE

        in_features = linear.in_features
        device = linear.device
        dtype = linear.dtype 
            
        self_aware_linear = type(in_features, in_features, bias=False, forward_type=forward_type, device=device, dtype=dtype) 
        self_aware_linear.unit_()

        if clone:
            linear = deepcopy(linear)

        return cls(linear, self_aware_linear)

class SelfAwareLinears(Finetune):
    def __init__(self, backbone, feat_dim, identical_classifier_initialization=False, pass_classifier=False, num_class=None, hidden_layers_only=False, forward_type=DualLinear.ForwardType.RANDOM, lamda_inconsistency=1.0, binomial_args = None, experiment: comet_ml.Experiment=None, **kwargs):
        super().__init__(backbone, feat_dim, identical_classifier_initialization, pass_classifier, num_class, hidden_layers_only, binomial_args, **kwargs)
        self.lamda_inconsistency = lamda_inconsistency
        self.forward_type = DualLinear.ForwardType[forward_type.upper()]
        self.exp = experiment 
        self.step = 0

        for m in self.modules():
            for name, c in m.named_modules():
                if isinstance(c, nn.Linear) and not isinstance(c, SelfAwareLinearLayer):
                    setattr(m, name, TripleLinear.from_linear(c, self.forward_type))

    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        self.task_idx = task_idx
        if len(self.classifiers) == 0:
            self.classifiers.append(TripleLinear.new(
                in_features=self.feat_dim,
                out_features=self.num_class,
                bias=False,
                forward_type=self.forward_type
            ).to(self.device))
        if not self.training:
            self.classifiers[-1].requires_grad_(False)
        if task_idx <= 0:
            return

        pass

    def observe(self, data, task_id=None):
        pred, acc, loss, logit = super().observe(data, task_id)
        inconsistency_loss = torch.stack([m.inconsistency_loss for m in self.modules() if isinstance(m, SelfAwareLinearLayer) if m.inconsistency_loss is not None]).flatten().mean()
        for m in self.modules():
            if isinstance(m, SelfAwareLinearLayer):
                m.inconsistency_loss = None
        


        assert inconsistency_loss.requires_grad

        if self.exp is not None:
            self.exp.log_metric('dual_linear_inconsistency_loss', float(inconsistency_loss))
            if self.step % 50 == 0:
                eranks = [m.known_rank() for m in self.modules() if isinstance(m, SelfAwareLinearLayer)]
                eranks = {
                    k: torch.stack([e[k] for e in eranks]).flatten().mean() for k in eranks[0].keys()
                }
                self.exp.log_metrics(
                dic=eranks,
                prefix='dual_linear_rank' 
                )
        self.step += 1
        
        return pred, acc, loss + inconsistency_loss * self.lamda_inconsistency, logit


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
        pass

    def get_parameters(self, config):
        train_parameters = []
        weight_decay_black_list = ['decoder']
        has_weight_decay = []
        no_weight_decay = []
        for name, param in self.named_parameters():
            if any([(w in name) for w in weight_decay_black_list]):
                no_weight_decay.append(param)
            else:
                has_weight_decay.append(param)
        train_parameters.append({"params": has_weight_decay})
        train_parameters.append({"params": no_weight_decay, "weight_decay": 0.0})
        return train_parameters