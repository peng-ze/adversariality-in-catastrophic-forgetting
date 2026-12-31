"""Shared implementation of the existing fixed-gradient-graph HVP.

No assumptions about data, loss, architecture or Hessian structure.
"""
import torch


@torch.enable_grad()
def frozen_gradient_hvp(grad_graph, initial_weights, vector):
    return list(torch.autograd.grad(
        grad_graph, inputs=initial_weights, grad_outputs=vector,
        retain_graph=True, create_graph=False,
    ))
