import torch 
from torch import nn, Tensor
from mlp_mixer_pytorch.mlp_mixer_pytorch import pair, partial, Rearrange, Reduce
from .skip_connections import _maker, ResidualConnection, DepthContributionArgs, BinomialArgs, BinomialPreNormSkipConnection, BinomialBeginner, BinomialEnder, BinomialContinuation
from dataclasses import dataclass


def FeedForward(dim, expansion_factor = 4, dropout = 0., dense = nn.Linear, make_activation=nn.GELU):
    inner_dim = int(dim * expansion_factor)
    return nn.Sequential(
        dense(dim, inner_dim),
        _maker(make_activation)(),
        nn.Dropout(dropout),
        dense(inner_dim, dim),
        nn.Dropout(dropout)
    )

class Idle(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(1.0), requires_grad=False)
    
    def forward(self, x: Tensor):
        return x * self.k

def MLPMixer_backbone(*, image_size, channels, patch_size, dim, depth, expansion_factor = 4, expansion_factor_token = 0.5, dropout = 0., make_activation=nn.GELU, make_normalization=nn.LayerNorm, make_skip_connection=partial(ResidualConnection, rezero=False), no_patch_mixer=False, hidden_layers_only=False, binomial_args: BinomialArgs=None, skip_connection_args: DepthContributionArgs=None, without_bias=False):
    if depth < 0:
        res = nn.Sequential(
            nn.Flatten(start_dim=1),
            Idle(),
        )
        res.physical_depth = lambda x: x + 2
        return res
    if depth * 2 != int(depth * 2):
        raise ValueError("Mixer depth must be an integer or a half-integer")
    half_layer = depth != int(depth)
    if half_layer and not no_patch_mixer:
        raise ValueError("Half-integer depth requires no_patch_mixer=True")
    image_h, image_w = pair(image_size)
    assert (image_h % patch_size) == 0 and (image_w % patch_size) == 0, 'image must be divisible by patch size'
    num_patches = (image_h // patch_size) * (image_w // patch_size)
    has_bias = (not binomial_args.will_be_activated) and (not without_bias)
    chan_first, chan_last = partial(nn.Conv1d, kernel_size=1, bias=has_bias), partial(nn.Linear, bias=has_bias) 
    make_skip_connection = partial(_maker(make_skip_connection), args=skip_connection_args)
    input_embedding = nn.Linear((patch_size ** 2) * channels, dim, bias=not without_bias).requires_grad_(not hidden_layers_only)
    if skip_connection_args.input_embedding_initialization_scaling != 1.0:
        with torch.no_grad():
            input_embedding.weight *= skip_connection_args.input_embedding_initialization_scaling
            if hasattr(input_embedding, 'bias') and input_embedding.bias is not None:
                input_embedding.bias *= skip_connection_args.input_embedding_initialization_scaling

    res = nn.Sequential(
        Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_size, p2 = patch_size),
        input_embedding if depth >= 0 else Idle(),
        BinomialBeginner(binomial_args=binomial_args),
        *[nn.Sequential(
            BinomialPreNormSkipConnection(dim, 
                    FeedForward(num_patches, expansion_factor, dropout, chan_first, make_activation=make_activation), make_normalization=make_normalization, make_skip_connection=make_skip_connection, binomial_args=binomial_args),
            BinomialPreNormSkipConnection(dim, FeedForward(dim, expansion_factor_token, dropout, chan_last, make_activation=make_activation), make_normalization=make_normalization, make_skip_connection=make_skip_connection, binomial_args=binomial_args)
        ) if not no_patch_mixer else 
            BinomialPreNormSkipConnection(dim, FeedForward(dim, expansion_factor_token, dropout, chan_last, make_activation=make_activation), make_normalization=make_normalization, make_skip_connection=make_skip_connection, binomial_args=binomial_args) 
        for _ in range(int(depth))],
        # A half block contributes one linear map: total DLN depth is 2*depth+2.
        *([nn.Linear(dim, dim, bias=has_bias)] if half_layer else []),
        # BinomialEnder(binomial_args=binomial_args),
        BinomialContinuation(
            _maker(make_normalization)(dim),
            Reduce('... b n c -> ... b c', 'mean'),
        )
    )
    res.physical_depth = lambda x: int(x * 2 + 2)
    return res

class MixerBackbone(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.model = MLPMixer_backbone(*args, **kwargs)
        
    def forward(self, *args, **kwargs):
        res = self.model(*args, **kwargs)
        return {
            'features': res
        }

def _mixer(pretrained, **kwargs):
    extra_kwargs = {}
    extra_kwargs['binomial_args'] = kwargs.get('binomial_args', BinomialArgs(False, None, 0.1, False))
    extra_kwargs['skip_connection_args'] = kwargs.get('skip_connection_args', DepthContributionArgs(1.0, 1.0))
    model = MixerBackbone(
        depth=kwargs.get('depth', 8),
        image_size=kwargs.get('image_size', 32),
        channels=kwargs.get('channels', 3),
        patch_size=kwargs.get('patch_size', 4),
        dim=kwargs.get('dim', 512),
        dropout=kwargs.get('dropout', 0.0),
        **extra_kwargs
    )
    if pretrained:
        raise NotImplementedError()
    if 'cosine_fc' in kwargs['args'].keys() and kwargs['args']['cosine_fc']:
        raise NotImplementedError()
    return model

def mixer(pretrained=False, progress=True, **kwargs):
    return _mixer(pretrained, **kwargs)

def _mixer_small(pretrained, **kwargs):
    passed_kwargs = {k: v for k, v in kwargs.items() if k != 'args' and k != 'always_training_bn'}
    passed_kwargs['depth'] = kwargs.get('depth', 8)
    passed_kwargs['image_size'] =kwargs.get('image_size', 28)
    passed_kwargs['channels'] =kwargs.get('channels', 1)
    passed_kwargs['patch_size'] =kwargs.get('patch_size', 4)
    passed_kwargs['dim'] =kwargs.get('dim', 192)
    passed_kwargs['dropout'] =kwargs.get('dropout', 0.0)
    passed_kwargs['hidden_layers_only'] = kwargs.get('hidden_layers_only', False)
    passed_kwargs['binomial_args'] = kwargs.get('binomial_args', BinomialArgs(False, 0.1, None, False))
    passed_kwargs['skip_connection_args'] = kwargs['skip_connection_args']
    passed_kwargs['expansion_factor'] = kwargs.get('expansion_factor', 4)
    passed_kwargs['expansion_factor_token'] = kwargs.get('expansion_factor_token', 0.5)
    passed_kwargs['without_bias'] = kwargs.get('without_bias', False)
    model = MixerBackbone(
        **passed_kwargs
    )
    if pretrained:
        raise NotImplementedError()
    if 'cosine_fc' in kwargs['args'].keys() and kwargs['args']['cosine_fc']:
        raise NotImplementedError()
    return model

def mixer_small(pretrained=False, progress=True, **kwargs):
    return _mixer_small(pretrained, **kwargs)
