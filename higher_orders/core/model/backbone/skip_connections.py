import torch
from torch import nn, Tensor
from dataclasses import dataclass
from abc import abstractmethod
from typing import Union, Callable
from comet_ml import Experiment
from functools import partial
import warnings

from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.conv import _ConvNd

from ...utils import AvoidDeepCopy

def _maker(value: Union[str, Callable]):
    if isinstance(value, str):
        return eval(value)
    else:
        return value



depth_dimension_name = 'depth'

@dataclass
class DepthContributionArgs:
    """
        Controls how much the deep parts (instead of "shallow parts", e.g., the input embedding and the classifier) participate in the training and contribute to the final output
    """
    rezero_initialization: float
    input_embedding_initialization_scaling: float


class SkipConnection(nn.Module):
    def __init__(self, args: DepthContributionArgs):
        super().__init__()
        self.args = args
    @abstractmethod
    def forward(self, x: Tensor, z: Tensor):
        raise NotImplementedError()
    @abstractmethod
    def binomial_forward(self, Xs: Tensor, Zs: Tensor):
        raise NotImplementedError()

class ResidualConnection(SkipConnection):
    def __init__(self, rezero=False, args: DepthContributionArgs=None):
        super().__init__(args)
        if rezero: # use rezero to stabilize training when there is no normalization
            self.alpha = nn.Parameter(torch.ones([1]) * self.args.rezero_initialization)
        else:
            self.alpha = 1
    def forward(self, x, z):
        return x + self.alpha * z
    
    def _pad(self, As: Tensor, end: str):
        assert As.names[0] == depth_dimension_name
        dim = len(As.shape)
        if end == 'left':
            head = [1, 0]
        elif end == 'right':
            head = [0, 1]
        else:
            raise NotImplementedError(f"padding to '{end}' end is not implemented")
        pad = tuple([0 for _ in range((dim - 1) * 2)] + head)
        padded_As = torch.nn.functional.pad(As.rename(None), pad, 'constant', 0.0, ).refine_names(depth_dimension_name, ...)
        return padded_As

    def binomial_forward(self, Xs, Zs):
        assert Xs.names[0] == depth_dimension_name, Xs.names
        assert Zs.names[0] == depth_dimension_name, Zs.names

        res = self._pad(Xs, 'right') + self.alpha * self._pad(Zs, 'left')
        return res


class IdentitySkipConnection(SkipConnection):
    def __init__(self, args=None):
        super().__init__(args)
    def forward(self, x, z):
        return z
    def binomial_forward(self, Xs, Zs):
        return Zs

class RezeroSkipConnection(ResidualConnection):
    def __init__(self, args: DepthContributionArgs=None):
        super().__init__(True, args)

Rezero = RezeroSkipConnection

@dataclass
class BinomialArgs:
    _activated: bool = False
    experiment: Experiment = None
    histogram_threshold: float = 1e-6
    will_be_activated: bool = True

    def __post_init__(self):
        if not isinstance(self.experiment, AvoidDeepCopy):
            self.experiment = AvoidDeepCopy(self.experiment) 

    @property
    def activated(self):
        if not self.will_be_activated:
            warnings.warn("Binomial statistics is not expected to be activated.")
        return self._activated


class BinomialStatisticsController:
    def __init__(self, binomial_args: BinomialArgs, activated=True):
        self.args = binomial_args
        self.activated = activated
        self.backup = self.args._activated

    def __enter__(self):
        self.args._activated = self.activated
        return self
    def __exit__(self, type, value, traceback):
        self.args._activated = self.backup

class PreNormSkipConnection(nn.Module):
    def __init__(self, dim, fn, make_normalization=nn.LayerNorm, make_skip_connection=partial(ResidualConnection, rezero=False)):
        super().__init__()
        self.fn = fn
        self.norm = _maker(make_normalization)(dim)
        self.skip: SkipConnection  = _maker(make_skip_connection)()

    def forward(self, x):
        return self.skip(x, self.fn(self.norm(x)))

class BinomialBeginner(nn.Module):
    def __init__(self, binomial_args: BinomialArgs=None):
        super().__init__()
        self.args = binomial_args
    @property
    def activated(self):
        if self.args is None:
            return False
        return self.args.activated
    def forward(self, x: Tensor):
        if not self.activated:
            return x
        if x.requires_grad:
            return x
        Xs = x.unsqueeze(dim=0).refine_names(depth_dimension_name, ...)
        return Xs

class BinomialEnder(nn.Module):
    def __init__(self, binomial_args: BinomialArgs=None):
        super().__init__()
        self.args = binomial_args
    @property
    def exp(self):
        if self.args is None:
            return None
        return self.args.experiment
    def _bird_view_histogram(self, ratios: Tensor):
        assert len(ratios.shape) == 1, ratios.shape
        assert ratios.names[0] == depth_dimension_name
        # depth = len(ratios)
        # intervals: Tensor = (torch.linspace(self.granularity, 1.0, int(1/self.granularity), device=ratios.device) * depth).round().type(torch.int) 
        cdf = ratios.cumsum(dim=0).rename(None)
        mask = cdf <= 1 - self.args.histogram_threshold
        filtered_cdf = cdf[mask]
        filtered_pdf = ratios.rename(None)[mask]
        # print(torch.linspace(self.granularity, 1.0, int(1/self.granularity), device=ratios.device), intervals, ratios)

        cdf = {f'{i}': float(p) for i, p in enumerate(filtered_cdf.rename(None))}
        pdf = {f'{i}': float(p) for i, p in enumerate(filtered_pdf.rename(None))}
        return {
            **{'cdf_' + k: v for k, v in cdf.items()},
            **{'pdf_' + k: v for k, v in pdf.items()}
        }



    def _log_measure(self, norms: Tensor, merged: Tensor, tag: str):
        assert norms.names[0] == depth_dimension_name
        summation = norms.sum(dim=depth_dimension_name, keepdim=True) # summation_norms.unsqueeze(dim=0).refine_names(depth_dimension_name)

        micro_ratio = (norms / summation).mean(dim=1)
        self.exp.log_metrics(self._bird_view_histogram(micro_ratio), f'binomial_{tag}_micro')
        self.exp.log_curve(
            f'binomial_pdf_curve_{tag}_micro',
            x=torch.arange(micro_ratio.shape[0]).numpy(), y=micro_ratio.flatten().cpu().numpy() 
        )

        macro_ratio = norms.mean(dim=1) / summation.mean(dim=1)
        self.exp.log_metrics(self._bird_view_histogram(macro_ratio), f'binomial_{tag}_macro')
        self.exp.log_curve(
            f'binomial_pdf_curve_{tag}_macro',
            x=torch.arange(macro_ratio.shape[0]).numpy(), y=macro_ratio.flatten().cpu().numpy() 
        )

    def _log(self, Xs: Tensor, S: Tensor, comment=''):
        assert Xs.names[0] == depth_dimension_name
        begin = 2
        norms = Xs.rename(None).flatten(begin).norm(dim=-1).refine_names(depth_dimension_name, ...)
        squared_norms = norms ** 2 
        summation_norms = S.rename(None).flatten(begin - 1).norm(dim=-1).refine_names(depth_dimension_name, ...)
        squared_summation_norms = summation_norms ** 2
        self._log_measure(norms, summation_norms, tag=comment + "L2")
        self._log_measure(squared_norms, squared_summation_norms, tag=comment + "Squared_L2")


    def _potential_log(self, Xs: Tensor, S: Tensor, comment=''):
        if self.exp is not None and self.args.activated:
            return self._log(Xs, S, comment)

    def forward(self, Xs: Tensor):
        if Xs.requires_grad:
            return Xs
        if Xs.names[0] != depth_dimension_name:
            return Xs
        S = Xs.sum(dim=depth_dimension_name) 
        self._potential_log(Xs, S)

        dimension_for_mean = list(range(len(Xs.shape)))[1:-1]
        mean_Xs = Xs.rename(None).mean(dim=dimension_for_mean, keepdim=True)
        mean_S = S.mean(dim=list(range(len(S.shape)))[:-1], keepdim=True)
        self._potential_log(Xs - mean_Xs, S - mean_S, 'signal_')
        return S


class BinomialPreNormSkipConnection(PreNormSkipConnection):
    def __init__(self, dim, fn, make_normalization=nn.LayerNorm, make_skip_connection=partial(ResidualConnection, rezero=False), binomial_args: BinomialArgs=None):
        super().__init__(dim, fn, make_normalization, make_skip_connection)
        self.args = binomial_args
    @property
    def exp(self):
        if self.args is None:
            return None
        return self.args.experiment
    def forward(self, Xs: Tensor):
        if Xs.names[0] != depth_dimension_name:
            return super().forward(Xs)
        assert isinstance(self.norm, nn.Identity) or isinstance(self.norm, _BatchNorm), f"Binomial statistics assume normalization layers that are essentially linear, but got {self.norm}"

        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) or isinstance(m, _ConvNd):
                if m.bias is not None:
                    warnings.warn(f"Binomial statistics assume homogeneous operation. However, module {name} of type {type(m)} has bias.", RuntimeWarning)
        
        flattened_Xs = Xs.rename(None).flatten(0, 1)
        flattened_Zs: Tensor = self.fn(self.norm(flattened_Xs))
        Zs = flattened_Zs.unflatten(dim=0, sizes=Xs.shape[:2])
        Zs = Zs.refine_names(depth_dimension_name, None, ...)
        return self.skip.binomial_forward(Xs, Zs)
                    
def continua_binomial(Xs: Tensor, fn: nn.Module):
    if Xs.names[0] != depth_dimension_name:
        return fn(Xs)
    return fn(Xs.rename(None)).refine_names(depth_dimension_name, ...)


class BinomialContinuation(nn.Sequential):
    def forward(self, Xs: Tensor):
        return continua_binomial(Xs, super().forward)