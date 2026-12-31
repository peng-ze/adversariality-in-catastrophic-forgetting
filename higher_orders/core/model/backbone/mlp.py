import torch
from torch import nn, Tensor
from comet_ml import Experiment
from dataclasses import dataclass
from typing import Callable, Union
from functools import partial
from .skip_connections import ResidualConnection, IdentitySkipConnection



@dataclass
class OptionalModule:
    module_if_true: Union[Callable, nn.Module]
    module_if_false: Union[Callable, nn.Module]

    def __call__(self, value):
        if isinstance(value, str) and value.lower() == 'none':
            value = False
        if isinstance(value, str):
            return eval(value)
        elif isinstance(value, bool):
            if value:
                value = self.module_if_true
            else:
                value = self.module_if_false 
        
        if isinstance(nn.Module):
            return value
        else:
            return value()


class MLP(nn.Module):
    def __init__(self, image_size=28, width: int=256, hidden_layer: int=1, residual=False, act=False, bias=True, normalization=None, experiment:Experiment=None, rezero=False, sub_mlp=False) -> None:
        super().__init__()
        if isinstance(image_size, tuple) or isinstance(image_size, list):
            _image_size = image_size
            image_size = 1
            for n in _image_size:
                image_size *= n
        elif isinstance(image_size, int):
            image_size = image_size * image_size
        self.exp = experiment

        self.act = OptionalModule(nn.ReLU, nn.Identity)(act)

        self.encoder = nn.Linear(image_size, width, bias=bias)
        self.sub_mlp = sub_mlp
        if self.sub_mlp:
            self.hidden_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(width, 4 * width, bias=bias),
                    self.act,
                    nn.Linear(4 * width, width, bias=bias)
                )
                for _ in range(int((hidden_layer - 1)//2))
            ])
            setattr(self, "act", nn.Identity())
        else:
            self.hidden_layers = nn.ModuleList([
                nn.Linear(width, width, bias=bias) for _ in range(hidden_layer - 1)
            ])

        if normalization is None or normalization == 'none':
            self.normalization = nn.Identity()
        elif normalization == 'LayerNorm':
            self.normalization = nn.LayerNorm(width, elementwise_affine=False, bias=False)
        else:
            raise NotImplementedError(f'Normalization {normalization} is not implemented')

        self.skip_connection = OptionalModule(partial(ResidualConnection, rezero=rezero), IdentitySkipConnection)(residual)
            

    def forward(self, x: Tensor):
        x = self.normalization(self.encoder(x.flatten(1)))
        x_norms = []
        for layer in self.hidden_layers:
            z = self.act(layer(self.normalization(x)))
            x = self.skip_connection(x, z)
            x_norms.append(float(x.norm(dim=-1).mean()))
        if self.exp is not None and self.exp.curr_step % 100 == 0 and self.training:
            self.exp.log_curve('hidden_layer_norm', list(range(len(x_norms))), x_norms, overwrite=True)
        return {'features': self.normalization(x)}

