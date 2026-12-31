"""Shared whitened DLN loss graph; HVP is the original frozen-gradient implementation."""
import torch
from torch import nn
from .frozen_gradient import frozen_gradient_hvp


def product(weights):
    value = weights[0]
    for weight in weights[1:]:
        value = weight @ value
    return value


def regression_loss(weights, target, coefficient):
    # Whitener gives X X^T = average_norm^2 I; coefficient includes empirical MSE scaling.
    return .5 * coefficient * (product(weights) - target).square().sum()


class FrozenDLN:
    @torch.enable_grad()
    def __init__(self, weights, target, coefficient):
        self.weights = [nn.Parameter(w.detach().clone()) for w in weights]
        self.target, self.coefficient = target.detach(), coefficient
        loss = regression_loss(self.weights, self.target, coefficient)
        self.grad_graph = torch.autograd.grad(loss, self.weights, create_graph=True)
        self.initial_loss = loss.detach()

    def hvp(self, vector):
        return frozen_gradient_hvp(self.grad_graph, self.weights, vector)

    @torch.no_grad()
    def trace(self):
        # Multilinearity: residual Hessian blocks within a single layer have zero trace.
        eye = torch.eye(self.weights[0].shape[0], device=self.target.device, dtype=self.target.dtype)
        prefixes = [eye]
        for w in self.weights:
            prefixes.append(w @ prefixes[-1])
        suffix = eye
        trace = self.target.new_zeros((), dtype=torch.float64)
        for i in reversed(range(len(self.weights))):
            trace += suffix.double().square().sum() * prefixes[i].double().square().sum()
            suffix = suffix @ self.weights[i]
        return trace * self.coefficient


@torch.no_grad()
def directional_loss_coefficients(weights, target, direction, coefficient=1., pmax=None):
    """Exact coefficients of loss(W + t*direction), including 1/p!.

    Only offline higher-order diagnostics use this finite DLN polynomial.
    The training HVP continues to use frozen_gradient_hvp without changes.
    A leading direction-batch dimension is optional.
    """
    depth = len(weights)
    pmax = 2*depth if pmax is None else min(int(pmax), 2*depth)
    terms = [weights[0].expand_as(direction[0]), direction[0]]
    for w, delta in zip(weights[1:], direction[1:]):
        following = []
        for order in range(min(len(terms), pmax)+1):
            value = w @ terms[order] if order < len(terms) else torch.zeros_like(terms[0])
            if order:
                value = value + delta @ terms[order-1]
            following.append(value)
        terms = following
    terms[0] = terms[0] - target
    values = []
    for order in range(pmax+1):
        values.append(.5*coefficient*sum(
            (terms[i].double()*terms[order-i].double()).sum((-2,-1))
            for i in range(max(0,order-len(terms)+1),min(order,len(terms)-1)+1)))
    return torch.stack(values, -1)
