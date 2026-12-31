import comet_ml
import matplotlib.axes
import matplotlib.figure
import torch
import math
from typing import Callable, List, Optional, Sequence, Union
from torch import nn, Tensor
from pyhessian import hessian, normalization, orthnormal, hessian_vector_product, group_product, group_add
from pyhessian.utils import get_params_grad
from typing import Union
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from .model import Finetune
from PIL import Image
from comet_ml import Experiment
from reloading import reloading


class MyHessian(hessian):
    def density(self, iter=100, n_v=1, v=None):
        """
        compute estimated eigenvalue density using stochastic lanczos algorithm (SLQ)
        iter: number of iterations used to compute trace
        n_v: number of SLQ runs
        """

        device = self.device
        eigen_list_full = []
        weight_list_full = []

        V = v

        for k in range(n_v):
            if V is None:
                # generate Rademacher random variables
                v = [
                    torch.randint_like(p, high=2, device=device)
                    for p in self.params
                ]
                for v_i in v:
                    v_i[v_i == 0] = -1
            else:
                v = V
            v = normalization(v)

            # standard lanczos algorithm initlization
            v_list = [v]
            w_list = []
            alpha_list = []
            beta_list = []
            ############### Lanczos
            for i in range(iter):
                self.model.zero_grad()
                w_prime = [torch.zeros(p.size()).to(device) for p in self.params]
                if i == 0:
                    if self.full_dataset:
                        _, w_prime = self.dataloader_hv_product(v)
                    else:
                        w_prime = hessian_vector_product(
                            self.gradsH, self.params, v)
                    alpha = group_product(w_prime, v)
                    alpha_list.append(alpha.cpu().item())
                    w = group_add(w_prime, v, alpha=-alpha)
                    w_list.append(w)
                else:
                    beta = torch.sqrt(group_product(w, w))
                    beta_list.append(beta.cpu().item())
                    if beta_list[-1] != 0.:
                        # We should re-orth it
                        v = orthnormal(w, v_list)
                        v_list.append(v)
                    else:
                        # generate a new vector
                        w = [torch.randn(p.size()).to(device) for p in self.params]
                        v = orthnormal(w, v_list)
                        v_list.append(v)
                    if self.full_dataset:
                        _, w_prime = self.dataloader_hv_product(v)
                    else:
                        w_prime = hessian_vector_product(
                            self.gradsH, self.params, v)
                    alpha = group_product(w_prime, v)
                    alpha_list.append(alpha.cpu().item())
                    w_tmp = group_add(w_prime, v, alpha=-alpha)
                    w = group_add(w_tmp, v_list[-2], alpha=-beta)

            T = torch.zeros(iter, iter).to(device)
            for i in range(len(alpha_list)):
                T[i, i] = alpha_list[i]
                if i < len(alpha_list) - 1:
                    T[i + 1, i] = beta_list[i]
                    T[i, i + 1] = beta_list[i]

            a_, b_ = torch.linalg.eig(T)
            eigen_list = a_.real
            weight_list = b_.real[0,:]**2
            eigen_list_full.append(list(eigen_list.cpu().numpy()))
            weight_list_full.append(list(weight_list.cpu().numpy()))

        return eigen_list_full, weight_list_full


    def trace(self, maxIter=100, tol=1e-3, order=1):
        """
        compute the trace of hessian using Hutchinson's method
        maxIter: maximum iterations used to compute trace
        tol: the relative tolerance
        """

        device = self.device
        trace_vhv = []
        trace = 0.

        for i in range(maxIter):
            self.model.zero_grad()
            v = [
                torch.randint_like(p, high=2, device=device)
                for p in self.params
            ]
            # generate Rademacher random variables
            for v_i in v:
                v_i[v_i == 0] = -1

            if order == 2:
                if self.full_dataset:
                    _, Hv = self.dataloader_hv_product(v)
                else:
                    Hv = hessian_vector_product(self.gradsH, self.params, v)
                trace_vhv.append(group_product(Hv, Hv).cpu().item())
            else:
                tmp_v = v
                for _ in range(order):
                    if self.full_dataset:
                        _, tmp_v = self.dataloader_hv_product(tmp_v)
                    else:
                        tmp_v = hessian_vector_product(self.gradsH, self.params, tmp_v)
                Hv = tmp_v

                trace_vhv.append(group_product(Hv, v).cpu().item())
            if abs(np.mean(trace_vhv) - trace) / (abs(trace) + 1e-6) < tol: #! `abs(trace)` is critical when traces are possible to have large negative eigenvalues
                return trace_vhv
            else:
                trace = np.mean(trace_vhv)
        print(f"Hessian trace: Exceeding maximum iterations {maxIter}")

        return trace_vhv


def get_params_update(model):
    """
    get model parameters and corresponding gradients
    """
    updates: list[Tensor] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        update = (param.update + 0.) if hasattr(param, 'update') and param.update is not None else None
        assert not isinstance(update, float), name
        updates.append(update)
    return updates

class GradientBackup:
    def __init__(self, model: nn.Module, backup_update=False, keep_gradient_within=False):
        self.model = model
        self.do_backup_update = backup_update
        self.keep_gradient_within = keep_gradient_within

    @torch.no_grad()
    def __enter__(self):
        _, self.grads = get_params_grad(self.model)
        self.updates = get_params_update(self.model)
        self.backup = {}
        if self.do_backup_update:
            self.update_backup = {}
        for name, p in self.model.named_parameters():
            self.backup[name] = p.grad
            if self.do_backup_update and hasattr(p, 'update'):
                self.update_backup[name] = p.update
        if not self.keep_gradient_within:
            self.model.zero_grad(True)
        # print(len(self.grads), self.grad_norm2(), self.grad_dim())
        return self
    @torch.no_grad()
    def __exit__(self, exception_type, exception_value, exception_traceback):
        # print(len(self.grads), self.grad_norm2(), self.grad_dim())
        for name, p in self.model.named_parameters():
            p.grad = self.backup[name]
            if self.do_backup_update and hasattr(p, 'update'):
                p.update = self.update_backup[name]
            # if p.grad is not None and not p.requires_grad:
                # print(name, "recovered but not used in approximation")

    # @torch.no_grad()
    # def grad_norm2(self):
        # res = 0
        # for g in self.grads:
            # if isinstance(g, Tensor):
                # res = res + g.norm() ** 2
            # else:
                # assert g == 0, g
        # return res
    @torch.no_grad()
    def update_norm2(self):
        res = 0
        for u in self.updates:
            if isinstance(u, Tensor):
                res = res + u.norm() ** 2
            else:
                assert u == 0, u
        return res
    # @torch.no_grad()
    # def grad_dim(self):
        # res = 0
        # for g in self.grads:
            # if isinstance(g, Tensor):
                # res = res + g.numel()
            # else:
                # assert g == 0, g
        # return res

    @torch.no_grad()
    def update_dim(self):
        res = 0
        for u in self.updates:
            if isinstance(u, Tensor):
                res = res + u.numel()
            else:
                assert u == 0, u
        return res

class RequiresGradBackup:
    def __init__(self, model: nn.Module):
        self.model = model
        self.require_grads = {}
    def __enter__(self):
        for name, p in self.model.named_parameters():
            self.require_grads[name] = p.requires_grad
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback):
        for name, p in self.model.named_parameters():
            p.requires_grad = self.require_grads[name]


class Products:
    def __init__(self, weights: list[Tensor]):
        self.weights = [None] + weights
        self.caches = {}

    def __len__(self):
        return len(self.weights) - 1

    def _get_from_1(self, a_inclusive: int, b_inclusive: int):
        assert b_inclusive == 1
        if  1 >  a_inclusive:
            res = torch.eye(self.weights[1].shape[1], device=self.weights[1].device)
            res.weight_indices = []
            return res
        if (a_inclusive, b_inclusive) not in self.caches:
            l = self._get_from_1(a_inclusive - 1, b_inclusive)
            res = self.weights[a_inclusive] @ l
            res.weight_indices = [a_inclusive] + l.weight_indices
            self.caches[(a_inclusive, b_inclusive)] = res
        return self.caches[(a_inclusive, b_inclusive)]

    def _get_from_L(self, a_inclusive: int, b_inclusive: int):
        assert a_inclusive == len(self)
        if b_inclusive > len(self):
            res = torch.eye(self.weights[-1].shape[0], device=self.weights[-1].device)
            res.weight_indices = []
            return res
        if (a_inclusive, b_inclusive) not in self.caches:
            r = self._get_from_L(a_inclusive, b_inclusive + 1)
            res = r @ self.weights[b_inclusive]
            res.weight_indices = r.weight_indices + [b_inclusive]

            self.caches[(a_inclusive, b_inclusive)] = res
        return self.caches[(a_inclusive, b_inclusive)]

    def get(self, a_inclusive: int, b_inclusive: int) -> Tensor:
        assert a_inclusive + 1 >= b_inclusive, (a_inclusive, b_inclusive)
        if b_inclusive == 1:
            return self._get_from_1(a_inclusive, b_inclusive)
        if a_inclusive == len(self):
            return self._get_from_L(a_inclusive, b_inclusive)
        raise NotImplementedError()
        if (a_inclusive, b_inclusive) not in self.caches:
            indices = list(reversed(range(b_inclusive, a_inclusive + 1)))
            assert indices[0] == a_inclusive and indices[-1] == b_inclusive
            res: Tensor = NotImplemented()
            for i in indices:
                if isinstance(res, float):
                    res = self.weights[i]
                else:
                    res = res @ self.weights[i]
            self.caches[(a_inclusive, b_inclusive)] = res
        return self.caches[(a_inclusive, b_inclusive)]

class HigherOrderStatistics:

    def __init__(self, task_idx: int, model: nn.Module, optim: torch.optim.Optimizer, exp: Experiment) -> None:
        self.model = model
        self.optim = optim
        self.exp = exp
        self.task_idx = task_idx

    # @property
    # def lr(self):
        # res = None
        # for pg in self.optim.param_groups:
            # if res is None:
                # res = pg['lr']
            # else:
                # assert res == pg['lr'], (res, pg['lr'])
        # return res

    @property
    def device(self):
        return next(self.model.parameters()).device

    def hessian_trace(self, X, Y, task_idx: int, order=1):
        assert self.task_idx is None or self.task_idx == task_idx
        with GradientBackup(self.model) as g:
            self.model.zero_grad(True)
            with torch.set_grad_enabled(True):
                loss_fn = self.model.get_loss_fn(self.task_idx) if hasattr(self.model, 'get_loss_fn') else nn.CrossEntropyLoss()
                h = MyHessian(model=self.model, criterion=loss_fn, data=(X, Y))
                #for name, p in self.model.named_parameters():
                    # if p.requires_grad:
                        # assert p.grad is not None, name
                hessian_trace = np.mean(h.trace(order=order, maxIter=300))
            self.model.zero_grad(True)
            return hessian_trace

    def hessian_top_eigenvalue(self, X, Y, task_idx: int):
        assert self.task_idx is None or self.task_idx == task_idx
        with GradientBackup(self.model) as g:
            self.model.zero_grad(True)
            with torch.set_grad_enabled(True):
                h = MyHessian(model=self.model, criterion=self.model.get_loss_fn(self.task_idx), data=(X, Y))
                # for name, p in self.model.named_parameters():
                    # if p.requires_grad:
                        # assert p.grad is not None, name
                top_eigenvalue = h.eigenvalues(top_n=1)[0][0]
            self.model.zero_grad(True)
            return top_eigenvalue


    @torch.no_grad()
    def random_forgetting(self, X, Y, task_idx: int, verbose = False):
        assert self.task_idx is None or self.task_idx == task_idx
        with GradientBackup(self.model) as g:
            hessian_trace = self.hessian_trace(X, Y, task_idx)
            if verbose:
                return float(
                    hessian_trace * g.update_norm2() / g.update_dim() / 2
                ), hessian_trace, g.update_norm2()
            else:
                return float(
                    hessian_trace * g.update_norm2() / g.update_dim() / 2
                )

    @torch.no_grad()
    def hessian_effective_rank(self, X, Y, task_idx: int, verbose=False, trace=None):
        if trace is None:
            trace = self.hessian_trace(X, Y, task_idx)
        trace_squared_h = self.hessian_trace(X, Y, task_idx, order=2)
        effective_rank = trace ** 2 / trace_squared_h
        if verbose:
            return effective_rank, trace, trace_squared_h, self.hessian_top_eigenvalue(X, Y, task_idx)
        else:
            return effective_rank

    @torch.no_grad()
    def hessian_collision_probability(self, X, Y, task_idx: int, verbose=False, trace=None):
        if trace is None:
            trace = self.hessian_trace(X, Y, task_idx)
        trace_squared_h = self.hessian_trace(X, Y, task_idx, order=2)
        collision_probability = trace_squared_h / trace ** 2
        if verbose:
            return collision_probability, trace, trace_squared_h
        else:
            return collision_probability


    @torch.no_grad()
    def inner(self, g1: list[Union[Tensor, float]], g2: list[Union[Tensor, float]]):
        res = 0
        assert len(g1) == len(g2), (len(g1), len(g2))
        for gg1, gg2 in zip(g1, g2):
            assert type(gg1) == type(gg2), (type(gg1), type(gg2))
            if isinstance(gg1, Tensor):
                assert gg1.shape == gg2.shape, (gg1.shape, gg2.shape)
                res += torch.dot(gg1.flatten(), gg2.flatten())
            else:
                assert gg1 == 0 or gg2 == 0, (gg1, gg2)
        return res

    @torch.no_grad()
    def gradient_product(self, update: list[Union[Tensor, float]], X, Y, task_idx: int):
        assert self.task_idx is None or self.task_idx == task_idx
        self.model.zero_grad(True)
        with torch.set_grad_enabled(True):
            output = self.model(X)
            loss_fn = self.model.get_loss_fn(task_idx) if hasattr(self.model, 'get_loss_fn') else nn.CrossEntropyLoss()
            loss = loss_fn(output, Y)
            print(loss)
            loss.backward()

        _, grad_old = get_params_grad(self.model)
        self.model.zero_grad(True)
        return self.inner(grad_old, update)

    @torch.no_grad()
    def projection_density(self, X, Y, task_idx: int, n_v=1):
        assert self.task_idx is None or self.task_idx == task_idx
        with GradientBackup(self.model) as g:
            self.model.zero_grad(True)
            with torch.set_grad_enabled(True):
                h = MyHessian(model=self.model, criterion=self.model.get_loss_fn(task_idx), data=(X, Y))
                return h.density(v=g.grads, n_v=n_v, iter=150)

    @torch.no_grad()
    def projection_density_by_topn(self, X, Y, task_idx: int, top_n=10, normalized_undivided_second_order_forgetting: Tensor=None):
        assert self.task_idx is None or self.task_idx == task_idx
        with GradientBackup(self.model) as g:
            self.model.zero_grad(True)
            with torch.set_grad_enabled(True):
                h = MyHessian(model=self.model, criterion=self.model.get_loss_fn(task_idx), data=(X, Y))
                eigenvalues, eigenvectors = h.eigenvalues(top_n=top_n)
            self.model.zero_grad(True)
            normalized_g = normalization(g.grads)
            weight = [
                group_product(v, normalized_g) ** 2 for v in eigenvectors
            ]
            # i_min, min_eigv = 0, eigenvalues[0]
            # for i, v in enumerate(eigenvalues):
                # if min_eigv > v:
                    # i_min = i
                    # min_eigv = v
            # weight[i_min] = 1 - (sum(weight) - weight[i_min])
            if normalized_undivided_second_order_forgetting is not None:
                normalized_undivided_second_order_forgetting = float(normalized_undivided_second_order_forgetting)
                virtual_weight = 1 - sum(weight)
                virtual_eigenvalue = (normalized_undivided_second_order_forgetting - sum([v * w for (v, w) in zip(eigenvalues, weight)])) / virtual_weight
                weight.append(virtual_weight)
                eigenvalues.append(virtual_eigenvalue)
            weight = [float(w) for w in weight]
            eigenvalues = [float(v) for v in eigenvalues]
            return [eigenvalues], [weight]


    @torch.no_grad()
    def approximated_forgetting(self, X, Y, task_idx: int, prefix="", *, verbose=False, step=None):
        assert self.task_idx is None or self.task_idx == task_idx
        with GradientBackup(self.model) as g:
            self.model.zero_grad(True)
            with torch.set_grad_enabled(True):
                loss_fn = self.model.get_loss_fn(task_idx) if hasattr(self.model, 'get_loss_fn') else nn.CrossEntropyLoss()
                h = MyHessian(model=self.model, criterion=loss_fn, dataloader=[(X, Y)])
                gHg, Hg = h.dataloader_hv_product(g.updates)
            self.model.zero_grad(True)
            second_order = gHg / 2
            grad_product = self.gradient_product(g.updates, X, Y, task_idx)
            self.model.zero_grad(True)
            first_order = +grad_product
            if self.exp is  not None:
                self.exp.log_metrics({
                    'first': float(first_order),
                    'second': float(second_order)
                }, prefix=prefix + 'approximations', step=step)
                self.exp.log_metric(prefix + 'update_norm', float(g.update_norm2().sqrt()))
            if verbose == 'very':
                return float(first_order), float(second_order), float(gHg), float(group_product(g.updates, g.updates))
            elif verbose:
                return float(first_order + second_order), float(gHg / group_product(g.updates, g.updates))
            return  float(
                first_order + second_order
            )

    @torch.no_grad()
    def parameter_count(self):
        updates = get_params_update(self.model)
        count = sum([u.numel() for u in updates])
        return count

    @torch.no_grad()
    def update_norm(self):
        updates = get_params_update(self)
        return self.inner(updates, updates)

    @torch.no_grad()
    def log_balancedness(self, logger: Experiment, weights: list[Tensor]):
        products = Products(weights)
        L = len(weights)
        def balancedness(LHS: Tensor, RHS: Tensor, eigenvalue_histogram=False, rescaled=False):
            if rescaled:
                a = (LHS * RHS).sum() / LHS.square().sum()
                LHS = a * LHS
            absolute: Tensor = torch.linalg.matrix_norm(LHS - RHS, ord='fro') ** 2
            relative: Tensor = absolute / (0.5 * torch.linalg.matrix_norm(LHS, ord='fro') ** 2 + 0.5 * torch.linalg.matrix_norm(RHS, ord='fro') ** 2)

            eigv_LHS, eigvec_LHS = torch.linalg.eig(LHS)
            eigv_RHS, eigvec_RHS = torch.linalg.eig(RHS)
            eigvec_LHS: Tensor = eigvec_LHS.real
            eigvec_RHS: Tensor = eigvec_RHS.real
            cos = (eigvec_LHS * eigvec_RHS).sum(dim=0).square().mean()

            if eigenvalue_histogram:
                eigv_LHS = eigv_LHS.real
                eigv_RHS = eigv_RHS.real
                logger.log_histogram_3d(eigv_LHS.flatten().cpu().numpy(), 'eigenvalues_LHS')
                logger.log_histogram_3d(eigv_RHS.flatten().cpu().numpy(), 'eigenvalues_RHS')

            return float(absolute), float(relative), float(cos)
        def neighbour_balancedness(i: int):
            W_i = weights[i-1]
            W_i_plus_1 = weights[i]
            LHS = W_i @ W_i.transpose(0, 1)
            RHS = W_i_plus_1.transpose(0, 1) @ W_i_plus_1
            return balancedness(LHS, RHS)
        def sectional_balancedness(i: int, eigenvalue_histogram=False):
            assert products.get(i, 1).weight_indices == list(reversed(range(1, i+1))), products.get(i, 1).weight_indices
            assert products.get(L, i+2).weight_indices == list(reversed(range(i+2, L+1))), products.get(L, i+2).weight_indices
            LHS = products.get(L, i+2).norm() ** 2 * products.get(i, 1) @ products.get(i, 1).T
            RHS = products.get(i-1, 1).norm() ** 2 * products.get(L, i+1).T @ products.get(L, i+1)
            print(products.get(L, i+2).norm() ** 2, torch.trace(products.get(i, 1) @ products.get(i, 1).T), products.get(i-1, 1).norm() ** 2, torch.trace(products.get(L, i+1).T @ products.get(L, i+1)))
            print("multiplied together:", torch.trace(LHS), torch.trace(RHS))
            return balancedness(LHS, RHS, eigenvalue_histogram, rescaled=True)


        nb_absolute = {}
        nb_relative = {}
        nb_cos = {}
        sb_absolute = {}
        sb_relative = {}
        sb_cos = {}
        for i in range(1, L):
            nb_absolute[str(i)], nb_relative[str(i)], nb_cos[str(i)] = neighbour_balancedness(i)
            sb_absolute[str(i)], sb_relative[str(i)], sb_cos[str(i)] = sectional_balancedness(i, eigenvalue_histogram=(i == L // 2))

        logger.log_metrics(nb_absolute, 'neighbour_balancedness_absolute')
        logger.log_metrics(nb_relative, 'neighbour_balancedness_relative')
        logger.log_metrics(nb_cos, 'neighbour_balancedness_cos')
        logger.log_metrics(sb_absolute, 'sectional_balancedness_absolute')
        logger.log_metrics(sb_relative, 'sectional_balancedness_relative')
        logger.log_metrics(sb_cos, 'sectional_balancedness_cos')


    @torch.no_grad()
    def log_target_agnostic_part(self, logger: Experiment, weights: list[Tensor]):
        products = Products(weights)
        L = len(weights)


        def vanilla(products=products, verbose=False):
            numerator = sum(products.get(L, i+1) @ products.get(L, i+1).T @ products.get(L, 1) @ products.get(i-1, 1).T @ products.get(i-1, 1) for i in range(1, L+1)).norm() ** 2
            trace_denominator = sum( products.get(L, i+1).norm() ** 2 * products.get(i-1, 1).norm() ** 2  for i in range(1, L+1))
            grad_denominator = sum((products.get(L, i+1).T @ products.get(L, 1) @ products.get(i-1,1).T).norm() ** 2 for i in range(1, L+1))

            if verbose:
                return numerator / (trace_denominator * grad_denominator), {
                    'numerator': numerator,
                    'trace_denominator': trace_denominator,
                    'grad_denominator': grad_denominator
                }
            return numerator / (trace_denominator * grad_denominator)

        vectorized_Sigmas = [torch.linalg.svdvals(w) for w in weights]
        Sigmas = [torch.diag(vS) for vS in vectorized_Sigmas]
        singular_products = Products(Sigmas)

        def singular_only(verbose=False):
            return vanilla(singular_products, verbose=verbose)

        def one_singular_only(layer_index=L//2, verbose=False):
            S = vectorized_Sigmas[layer_index]
            numerator = (L * S ** (3 * L - 2)).norm().square()
            trace_denominator = sum( (S ** (L-i)).norm().square() * (S ** (i-1)).norm().square() for i in range(1, L+1))
            grad_denominator = L * (S ** (2 * L - 1)).norm().square()
            if verbose:
                return numerator / (trace_denominator * grad_denominator), {
                    'numerator': numerator,
                    'trace_denominator': trace_denominator,
                    'grad_denominator': grad_denominator
                }
            return numerator / (trace_denominator * grad_denominator)


        def trace_denominator_simplified():
            """
                This is too loose
            """
            S = vectorized_Sigmas[L // 2]
            numerator = (L * S ** (3 * L - 2)).norm().square()
            trace_denominator = L * (S ** (L-1)).norm().square() * S.shape[0]
            assert trace_denominator >= sum( (S ** (L-i)).norm().square() * (S ** (i-1)).norm().square() for i in range(1, L+1)), (trace_denominator, sum( (S ** (L-i)).norm().square() * (S ** (i-1)).norm().square() for i in range(1, L+1)))
            grad_denominator = L * (S ** (2 * L - 1)).norm().square()
            return numerator / (trace_denominator * grad_denominator)

        def rank():
            S = Sigmas[L // 2]
            return 1 / (S.shape[0] * effective_rank(S, 2*(L-1)))

        def tightened_rank():
            S = Sigmas[L // 2]
            hidden_dim = S.shape[0]
            return 1 / ((1 / 2 + 1 / L) * (hidden_dim + effective_rank(S, L-1)) * effective_rank(S, 2*(L-1)))

        def tightened_rank2():
            S = Sigmas[L // 2]
            gradual_ranks = [
                effective_rank(S ** (2 * min(L - i, i - 1))) if min(L-i, i-1) > 0 else S.shape[0] 
            for i in range(1, L+1)] 
            return 1 / (sum(gradual_ranks) / L * effective_rank(S, (2*(L-1))))

        def tightened_rank3():
            S = Sigmas[L // 2]
            gradual_ranks = [
                effective_rank(S ** (2 * min(L - i, i - 1))) if min(L-i, i-1) > 0 else S.shape[0] 
            for i in range(1, L+1)] 
            gradual_ranks2 = [
                effective_rank(S ** (2 * min(2 * L - i, i - 1))) if min(2 * L-i, i-1) > 0 else S.shape[0] 
            for i in range(1, L+1)] 
            gradual_ranks3 = [
                effective_rank(S ** (2 * max(i+j-2, 3*L-(i+j)))) if max(i+j-2, 3*L-(i+j)) > 0 else S.shape[0] 
            for i in range(1, L+1) for j in range(1, L+1)] 
            dim_x = S.shape[0]
            K_numerator = (1 + sum(gradual_ranks3) / (L**2 * dim_x))
            K_denominator = (sum(gradual_ranks) / L) * (1 + sum(gradual_ranks2) / (L * dim_x))
            K = K_numerator / K_denominator
            return K / effective_rank(S, (2*(L-1)))

        def agnostic_and_dependent_one_singular():
            S = Sigmas[L // 2]
            dim_x = S.shape[0]
            trace_denominator = sum(torch.linalg.matrix_power(S, L-i).norm()**2 * torch.linalg.matrix_power(S, i-1).norm()**2 for i in range(1, L+1))
            numerator_agnostic = torch.linalg.matrix_norm(L * torch.linalg.matrix_power(S, 3*L-2), ord='fro') ** 2
            denominator_agnostic = trace_denominator * L * torch.linalg.matrix_power(S, 2*L-1).norm()**2
            numerator_dependent = sum(torch.linalg.matrix_power(S, i+j-2).norm()**2 * torch.linalg.matrix_power(S, 3*L -i - j).norm()**2  for i in range(1, L+1) for j in range(1, L+1)) / dim_x
            denominator_dependent = trace_denominator * sum(torch.linalg.matrix_power(S, i-1).norm()**2 * torch.linalg.matrix_power(S, 2*L-i).norm()**2  for i in range(1, L+1)) / dim_x 

            print("parts:", numerator_agnostic / denominator_agnostic, numerator_dependent / denominator_dependent)

            return (numerator_agnostic + numerator_dependent) / (denominator_agnostic + denominator_dependent)




        vanilla_value, vanilla_verbose = vanilla(verbose=True)
        shallow, shallow_verbose = one_singular_only(0, verbose=True)
        deep, deep_verbose = one_singular_only(L-1, verbose=True)
        one_singular_only_value, one_singular_verbose = one_singular_only(verbose=True)

        logger.log_metrics(
            {
                'vanilla': float(vanilla_value),
                'singular': float(singular_only()),
                'one_singular_shallow': float(shallow),
                'one_singular_deep': float(deep),
                'one_singular': float(one_singular_only_value),
                'with_trace_denominator_simplified': float(trace_denominator_simplified()),
                'rank': float(rank()),
                'tightened_rank': float(tightened_rank()),
                'tightened_rank2': float(tightened_rank2()),
                'tightened_rank3': float(tightened_rank3()),
                'full': float(agnostic_and_dependent_one_singular()),
                'relative_diff:vanilla_vs_one_singular': float((vanilla_value - one_singular_only()).abs() / vanilla_value),
            },
            prefix='target_agnostic_part'
        )
        for name, verbose in [('one_singular_shallow', shallow_verbose), ('one_singular_deep', deep_verbose), ('one_singular', one_singular_verbose)]:
            logger.log_metrics(
                {
                    f'numerator': float(verbose['numerator'] / vanilla_verbose['numerator']),
                    f'trace_denominator': float(verbose['trace_denominator'] / vanilla_verbose['trace_denominator']),
                    f'grad_denominator': float(verbose['grad_denominator'] / vanilla_verbose['grad_denominator']),
                },
                prefix=f'agnostic_part_deviation_{name}'
            )

        for name, verbose in [('one_singular_shallow', shallow_verbose), ('one_singular_deep', deep_verbose), ('one_singular', one_singular_verbose)]:
            logger.log_metrics(
                {
                    f'numerator': float(verbose['numerator'] - vanilla_verbose['numerator']),
                    f'trace_denominator': float(verbose['trace_denominator'] - vanilla_verbose['trace_denominator']),
                    f'grad_denominator': float(verbose['grad_denominator'] - vanilla_verbose['grad_denominator']),
                },
                prefix=f'agnostic_part_difference_{name}'
            )

        return {
            'target_agnostic_part': rank(),
            'tightened_target_agnostic_part': tightened_rank(),
            'tightened2_target_agnostic_part': tightened_rank2(),
            'tightened3_target_both_parts': tightened_rank3()
        }

    def log_middle_space_alignment(self, logger: Experiment, weights: list[Tensor], Phi: Tensor):

        if not len(weights) == 2:
            return

        def decompose(l: list[Tensor], r: list[Tensor]) -> tuple[Tensor, Tensor]:
            """
                Decompose  W_(i-1) ... W_1 W_0 Phi^T W_L W_(L-1) ... W_(i+2)
            """
            if len(l) + len(r) > 1:
                product: Tensor = torch.linalg.multi_dot(list(reversed(r)) + [Phi.T] + list(reversed(l)))
            else:
                product = Phi.T
            svds = product.svd()
            return svds[0], torch.linalg.svdvals(product), svds[-1]

        rank = 36 
        res = {}
        signal_spectral_norm = {}
        signal_minimum_singular_value = {}
        for i in range(len(weights) - 1):
            L, sigmas, R = decompose(l=weights[i+2:], r=weights[:i])
            print(f"sigma_({rank}):", sigmas[rank-1].item(), f"sigma_({rank} + 1):", (sigmas[rank].item() if rank < len(sigmas) else 0))
            res[str(i)] = torch.linalg.matrix_norm((R.T @ weights[i+1] - L.T @ weights[i].T)[:rank, :], ord=2).item()
            signal_spectral_norm[str(i)] = torch.linalg.matrix_norm((R.T @ weights[i+1])[:rank, :], ord=2).item()
            signal_minimum_singular_value[str(i)] = torch.linalg.matrix_norm((R.T @ weights[i+1])[:rank, :], ord=-2).item()


        normalized_res = {}
        U_Phi, sigmas_Phi, V_Phi = torch.svd(Phi)
        for i in range(len(weights) - 1):
            normalized_res[str(i)] = torch.linalg.matrix_norm((((U_Phi.T @ weights[i+1]) @ torch.linalg.pinv((weights[i] @ V_Phi).T))[:rank, :rank] - torch.eye(rank, device=U_Phi.device)), ord=2).item()

        signal_U = U_Phi.T @ weights[1]
        signal_V = weights[0] @ V_Phi
        signal_weight = signal_U @ signal_V 
        delta = signal_weight - sigmas_Phi.diag()
        anti_symmetric_part = (delta - delta.T) / 2
        symmetric_part = (delta + delta.T) / 2

        signal_weight_symmetric_part = (signal_weight + signal_weight.T) / 2
        uncentered_alignment = signal_U @ torch.linalg.pinv(signal_V.T)
        symmetric_uncentered_alignment = (uncentered_alignment + uncentered_alignment.T) / 2

        lr = self.optim.param_groups[0]['lr'] 
        identity_matrix = torch.eye(delta.shape[0], device=delta.device)
        rate_1 = torch.linalg.matrix_norm(identity_matrix + lr * delta, ord=2) 
        rate_2 = torch.linalg.matrix_norm(torch.linalg.pinv(identity_matrix - lr * delta.T @ signal_U @ torch.linalg.pinv(signal_V.T)), ord=2)
        rate_2_approximated = torch.linalg.matrix_norm(identity_matrix + lr * delta.T @ signal_U @ torch.linalg.pinv(signal_V.T), ord=2)

        essential_rate_2 = delta.T @ signal_U @ torch.linalg.pinv(signal_V.T)
        symmetric_essential_rate_2 = (essential_rate_2 + essential_rate_2.T) / 2

        def outer_symmetrize(A: Tensor):
            """
                Given a matrix A, a symmetric block matrix
                    0       A
                    A^T     0
                is returned.
            """
	        # Check if A is a square matrix
            if A.ndim != 2 or A.size(0) != A.size(1):
                raise ValueError("Input must be a square matrix.")
            n = A.size(0)
            B = torch.zeros((2 * n, 2 * n), dtype=A.dtype, device=A.device)
	        # Fill in the blocks of the output tensor
            B[:n, n:] = A
            B[n:, :n] = A.T
            return B

        outer_symmetric_uncentered_alignment = outer_symmetrize(uncentered_alignment) 

        U_uncentered_alignment, sigma_uncentered_alignment, V_uncentered_alignment = torch.svd(uncentered_alignment)
        least_minimal_effort_eigenvalues_uncentered_alignment = ((V_uncentered_alignment.T @ U_uncentered_alignment).diag().sign() * sigma_uncentered_alignment).sort()[0].unique(sorted=False)

        logger.log_metrics(
            prefix='least_minimal_effort_eigenvalues_of_uncentered_alignment',
            dic={
                str(i): float(e) for i, e in enumerate(least_minimal_effort_eigenvalues_uncentered_alignment[:5]) if e < 0.01 or i < 2
            }
        )




        
        logger.log_metrics(
            dic=res,
            prefix="middle_signal_space_alignment"
        )

        logger.log_metrics(
            dic=normalized_res,
            prefix="middle_signal_space_alignment_normalized"
        )
        logger.log_metric(
            name='Delta_anti_symmetric_part_fro', 
            value=torch.linalg.matrix_norm(anti_symmetric_part, ord='fro').item()
        )
        logger.log_metric(
            name='Delta_anti_symmetric_part_spectral', 
            value=torch.linalg.matrix_norm(anti_symmetric_part, ord=2).item()
        )
        logger.log_metric(
            name='Delta_symmetric_part_fro', 
            value=torch.linalg.matrix_norm(symmetric_part, ord='fro').item()
        )
        logger.log_metric(
            name='Delta_symmetric_part_spectral', 
            value=torch.linalg.matrix_norm(symmetric_part, ord=2).item()
        )

        logger.log_metric(
            name='Delta_norm', 
            value=torch.linalg.matrix_norm(delta, ord='fro').item()
        )

        least_singular_value_reals = torch.linalg.eigvals(signal_weight).real.sort()[0].unique(sorted=False)
        logger.log_metrics(
            prefix='least_eigenvalue_reals_of_weight_product',
            dic={
                str(i): float(e) for i, e in enumerate(least_singular_value_reals[:5]) if e < 0.01 or i < 2
            }
        )

        least_singular_value_reals_of_rate2 = torch.linalg.eigvals(-symmetric_essential_rate_2).real.sort()[0].unique(sorted=False)
        logger.log_metrics(
            prefix='least_eigenvalue_reals_of_symmetric_rate2_essential_part',
            dic={
                str(i): float(e) for i, e in enumerate(least_singular_value_reals_of_rate2[:5]) if e < 0.01 or i < 2
            }
        )

        least_eigen_value_reals_symmetric_uncentered_alignment = torch.linalg.eigvals(symmetric_uncentered_alignment).real.sort()[0].unique(sorted=False)
        logger.log_metrics(
            prefix='least_eigenvalue_reals_of_symmetric_uncentered_alignment',
            dic={
                str(i): float(e) for i, e in enumerate(least_eigen_value_reals_symmetric_uncentered_alignment[:5]) if e < 0.01 or i < 2
            }
        )

        least_eigen_value_reals_uncentered_alignment = torch.linalg.eigvals(uncentered_alignment).real.sort()[0].unique(sorted=False)
        logger.log_metrics(
            prefix='least_eigenvalue_reals_of_uncentered_alignment',
            dic={
                str(i): float(e) for i, e in enumerate(least_eigen_value_reals_uncentered_alignment[:5]) if e < 0.01 or i < 2
            }
        )

        logger.log_metrics(
            dic={
                "rate_1": rate_1.item(),
                "rate_2": rate_2.item(),
                "rate_2_approximated": rate_2_approximated.item(),
                "product": (rate_1 * rate_2).item(),
            },
            prefix="rate_of_auto_alignment"
        )

        logger.log_metrics(
            dic=signal_spectral_norm,
            prefix="signal_spectral_norm"
        )

        logger.log_metrics(
            dic=signal_minimum_singular_value,
            prefix="signal_minimum_singular_value"
        )

        logger.log_metrics(
            dic={str(i): torch.linalg.matrix_norm(weights[i], ord=2) for i in range(len(weights))},
            prefix="spectral_norm"
        )
    def log_global_induced_signal_space(self, logger: Experiment, weights: list[Tensor], Phi: Tensor):
        def do_log(inducer: Tensor, label: str, rank:int=None):
            if rank is None:
                rank = int((torch.linalg.matrix_norm(inducer, ord='nuc').square() / torch.trace(inducer @ inducer.T)).round())

            U, _, Vh = torch.linalg.svd(inducer)
            V = Vh.T
            U_signal = U[:, :rank]
            V_signal = V[:, :rank]
            prefix = [torch.eye(weights[0].shape[0], device = weights[0].device)]
            for w in weights:
                prefix.append(w @ prefix[-1])
            suffix = [torch.eye(weights[-1].shape[0], device = weights[-1].device)]
            for w in reversed(weights):
                suffix.append(suffix[-1] @ w)
            suffix = list(reversed(suffix))
            assert len(suffix) == len(prefix)
            signal_prefix = []
            signal_suffix = []
            noise_prefix = []
            noise_suffix = []
            for i in range(len(prefix)):
                signal_prefix.append(prefix[i] @ V_signal @ V_signal.T)
                noise_prefix.append(prefix[i] - signal_prefix[-1])
                signal_suffix.append(U_signal @ U_signal.T @ suffix[i])
                noise_suffix.append(suffix[i] - signal_suffix[-1])
            
            logger.log_curve(
                name=f'{label}_induced_signal_prefix',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').item() for s in signal_prefix],
            )
            logger.log_curve(
                name=f'{label}_induced_noise_prefix',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').item() for s in noise_prefix],
            )
            logger.log_curve(
                name=f'{label}_induced_signal_suffix',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').item() for s in signal_suffix],
            )
            logger.log_curve(
                name=f'{label}_induced_noise_suffix',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').item() for s in noise_suffix],
            )
            logger.log_curve(
                name=f'{label}_induced_signal_prefix_log',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').log().item() for s in signal_prefix],
            )
            logger.log_curve(
                name=f'{label}_induced_noise_prefix_log',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').log().item() for s in noise_prefix],
            )
            logger.log_curve(
                name=f'{label}_induced_signal_suffix_log',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').log().item() for s in signal_suffix],
            )
            logger.log_curve(
                name=f'{label}_induced_noise_suffix_log',
                x=[i for i in range(len(signal_prefix))],
                y=[torch.linalg.matrix_norm(s, ord='fro').log().item() for s in noise_suffix],
            )

        rank = int((torch.linalg.matrix_norm(Phi, ord='nuc').square() / torch.trace(Phi @ Phi.T)).round())
        print("Effective rank of Phi:", rank)

        do_log(Phi, 'Φ', rank=rank)
        do_log(torch.linalg.multi_dot(list(reversed([torch.eye(weights[0].shape[1], device=weights[0].device)] + weights))), 'W', rank=rank)

        
    @torch.no_grad()
    def expected_new_task_update_norm2_upperbound(self, task_idx, k: float, deviation: float, verbose=False, data: dict[str, Tensor]=None, logger: Experiment =None, Phi: Tensor=None):
        model: Finetune = self.model
        assert isinstance(model, Finetune), type(model)
        backbone = model.backbone
        weights: list[torch.Tensor] = []
        for name, m in backbone.named_modules():
            if isinstance(m, nn.Linear) and 'prototype' not in name:
                assert m.bias is None, name
                weights.append(m.weight)
                assert m.weight.requires_grad, name
                # print(name)

        L = len(weights)

        classifier_weight: torch.Tensor = model.classifiers[task_idx].weight

        prefix_product: list[torch.Tensor] = [torch.eye(weights[0].shape[1] if L > 0 else classifier_weight.shape[1], device=weights[0].device if L > 0 else classifier_weight.device)]
        prefix_product[0].start = 1
        prefix_product[0].end = 0
        for i, w in enumerate(weights):
            p = w @ prefix_product[-1]
            p.start = prefix_product[-1].start
            p.end = prefix_product[-1].end + 1
            prefix_product.append(p)
        # prefix_product: [I, W_(1:1), W_(2:1), ..., W_(L-1: 1)]

        # assert model.classifiers[task_idx].bias is None, task_idx
        # assert model.classifiers[task_idx].alpha == 1, (task_idx, model.classifiers[task_idx].alpha)
        classifier_weight.start = L + 1
        classifier_weight.end = L + 1
        suffix_product: list[torch.Tensor] = [torch.eye(classifier_weight.shape[0], device=classifier_weight.device), classifier_weight]
        for w in reversed(weights):
            p = suffix_product[-1] @ w
            p.start = suffix_product[-1].start - 1
            p.end = suffix_product[-1].end
            suffix_product.append(p)
        suffix_product = [p for p in reversed(suffix_product)]
        # suffix_product: [W_(L:i+1)]



        # assert  (classifier_weight @ prefix_product[-1] - suffix_product[0]).norm() < 2e-3, (classifier_weight @ prefix_product[-1] - suffix_product[0]).norm()
        all_product = suffix_product[0]
        dim_x = all_product.shape[-1]
        # print("Dimension of inputs:", dim_x)

        # loss_fn = model._loss_fn
        # pred = (all_product @ data['image'].flatten(1).T).T
        # loss = loss_fn(pred, data['label'], data)
        # print(loss)



        for l in range(1, L+1):
            assert prefix_product[l-1].start == 1, (l, (prefix_product[l-1].start, prefix_product[l-1].end))
            assert prefix_product[l-1].end == l-1, (l, (prefix_product[l-1].start, prefix_product[l-1].end))
            assert suffix_product[l].start == l+1, (l, (suffix_product[l].start, suffix_product[l].end))
            assert suffix_product[l].end== L+1, (l, (suffix_product[l].start, suffix_product[l].end))
        assert all_product.start == 1 and all_product.end == L+1, (L, (all_product.start, all_product.end))

        # print([ torch.linalg.matrix_norm(suffix_product[l].T @ all_product @ prefix_product[l-1].T, ord='fro') ** 2 for l in range(1, L + 1)])

        term1 = torch.stack([ torch.linalg.matrix_norm(suffix_product[l].T @ all_product @ prefix_product[l-1].T, ord='fro') ** 2 for l in range(1, L + 1 + 1)]).sum()
        term2_upperbound = k * (1 + deviation) * sum([torch.linalg.matrix_norm(prefix_product[l-1], ord='fro') ** 2 * torch.linalg.matrix_norm(suffix_product[l], ord='fro') ** 2 for l in range(1, L+1)]) / dim_x

        erank_term1: Tensor = torch.linalg.matrix_norm(
            torch.stack([ suffix_product[l] @ suffix_product[l].T @ all_product @ prefix_product[l-1].T @ prefix_product[l-1]  for l in range(1, L+1 + 1)]).sum(dim=0),
        ord='fro') ** 2
        assert erank_term1.numel() == 1, erank_term1.shape
        erank_term2 = torch.stack([ (prefix_product[i-1].T @ prefix_product[i-1] @ prefix_product[j-1].T @ prefix_product[j-1]).trace() * (suffix_product[i] @ suffix_product[i].T @ suffix_product[j] @ suffix_product[j].T).trace() for i in range(1, L+1 + 1) for j in range(1, L+1 + 1) ]).sum() * k * (1 - deviation) / dim_x
        assert erank_term2.numel() == 1, erank_term2.shape

        other_results = {}
        if logger is not None:
            # self.log_balancedness(logger, weights + [classifier_weight])
            bounds_for_target_agnostic_part = self.log_target_agnostic_part(logger, weights + [classifier_weight])
            bounds_for_target_dependent_part = {k.replace('agnostic', 'dependent'): v for k, v in bounds_for_target_agnostic_part.items()} # TODO

            other_results.update(bounds_for_target_agnostic_part)
            other_results.update(bounds_for_target_dependent_part)


            if Phi is not None:
                self.log_middle_space_alignment(logger, weights + [classifier_weight], Phi)
                self.log_global_induced_signal_space(logger, weights + [classifier_weight], Phi)
                W = torch.linalg.multi_dot(list(reversed(weights + [classifier_weight, torch.eye(classifier_weight.shape[0], device=classifier_weight.device)])))
                alignment_with_ground_truth = (Phi @ torch.linalg.pinv(W)).diag().sort()[0]
                inversion_based = 1 - alignment_with_ground_truth[-(int(effective_rank_for_asymmetric(Phi))-1):]
                logger.log_metrics(
                    dic={
                        'mse': float(torch.linalg.matrix_norm(W - Phi, ord='fro') / torch.linalg.matrix_norm(Phi, ord='fro')),
                        'inversion_based_max': float(inversion_based.max()),
                        'inversion_based_mean': float(inversion_based.mean()),
                        'inversion_based_min': float(inversion_based.min()),
                    },
                    prefix='relative_training_loss',
                )

        if verbose:
            return term1 + term2_upperbound, term1, term2_upperbound, erank_term1, erank_term2, other_results
        else:
            return term1 + term2_upperbound



class TheoreticalForgetting:
    def __init__(self, name: str):
        self.delta: list[float] = []
        self.init_losses: list[float] = []
        self.name = name
    def after_task(self, loss, task_idx=None):
        if task_idx is None:
            task_idx = len(self.delta)
        while task_idx >= len(self.delta):
            self.delta.append(None)
            self.init_losses.append(None)

        self.delta[task_idx] = 0.0
        self.init_losses[task_idx] = float(loss)

    def update(self, task_idx, theoretical_increase):
        self.delta[task_idx] += float(theoretical_increase)
    def synchronize(self, task_idx, value):
        self.delta[task_idx] = float(value - self.init_losses[task_idx])
    def partially_synchronize(self, task_idx, delta):
        self.delta[task_idx] = float(delta)

    @property
    def losses(self):
        return [d + init for d, init in zip(self.delta, self.init_losses)]

@torch.set_grad_enabled(True)
def hessian_spectrum(model: nn.Module, X, Y, task_idx: int, n_v=1):
    h = MyHessian(model, model.get_loss_fn(task_idx), data=(X, Y))
    return h.density(n_v=n_v, iter=150)

def fig2img(fig: matplotlib.figure.Figure):
    """Convert a Matplotlib figure to a PIL Image and return it"""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, dpi=200)
    buf.seek(0)
    img = Image.open(buf)
    return img

def get_esd_plot(eigenvalues, weights, dump_path: str=None):
    density, grids = density_generate(eigenvalues, weights)
    if dump_path is not None:
        torch.save(density, dump_path + '_density.pth')
        torch.save(grids, dump_path + '_density_grids.pth')
    fig, ax = plt.subplots()
    ax: matplotlib.axes.Axes
    ax.semilogy(grids, density + 1.0e-7)
    ax.set_ylabel('Density (Log Scale)', fontsize=14, labelpad=10)
    ax.set_xlabel('Eigenvlaue', fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    rng = float(np.max(eigenvalues) - np.min(eigenvalues))
    ax.axis([np.min(eigenvalues) - 0.05 * rng, np.max(eigenvalues) + 0.05 * rng, None, None])
    fig.tight_layout()
    img = fig2img(fig)
    plt.close(fig)
    return img


@reloading
def get_cdf_plot(eigenvalues, weights, weighted_by_self=False, dump_path:str=None):
    cdf, grids = cdf_generate(eigenvalues, weights, weighted_by_self=weighted_by_self)
    if dump_path is not None:
        torch.save(cdf, dump_path + '_cdf.pth')
        torch.save(grids, dump_path + '_cdf_grids.pth')
    fig, ax = plt.subplots()
    ax: matplotlib.axes.Axes
    ax.semilogy(grids, cdf + 1.0e-7)
    if min([p for p in cdf if p > 0]) > 0.1 or True:
        ax.set_yscale('linear')
        ax.set_ylabel('CDF', fontsize=14, labelpad=10)
    else:
        ax.set_ylabel('CDF (Log Scale)', fontsize=14, labelpad=10)
    ax.set_xlabel('Eigenvlaue', fontsize=14, labelpad=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    rng = float(np.max(eigenvalues) - np.min(eigenvalues))
    ax.axis([np.min(eigenvalues) - 0.05 * rng, np.max(eigenvalues) + 0.05 * rng, None, None])
    fig.tight_layout()
    img = fig2img(fig)
    plt.close(fig)
    return img


def density_generate(eigenvalues,
                     weights,
                     num_bins=10000,
                     sigma_squared=1e-5,
                     overhead=0.01):

    eigenvalues = np.array(eigenvalues)
    weights = np.array(weights)

    lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + overhead
    lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - overhead

    grids = np.linspace(lambda_min, lambda_max, num=num_bins)
    sigma = sigma_squared * max(1, (lambda_max - lambda_min))

    num_runs = eigenvalues.shape[0]
    density_output = np.zeros((num_runs, num_bins))

    for i in range(num_runs):
        for j in range(num_bins):
            x = grids[j]
            tmp_result = gaussian(eigenvalues[i, :], x, sigma)
            density_output[i, j] = np.sum(tmp_result * weights[i, :])
    density = np.mean(density_output, axis=0)
    normalization = np.sum(density) * (grids[1] - grids[0])
    density = density / normalization
    return density, grids

def cdf_generate(
                    eigenvalues,
                    weights,
                    num_bins=10000,
                    overhead=0.01,
                    weighted_by_self=False,
                    interpolated=True,
                    rank_only=False
):

    eigenvalues = np.array(eigenvalues)
    weights = np.array(weights)

    if interpolated:
        if rank_only:
            raise NotImplemented()
        lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + overhead
        lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - overhead

        grids = np.linspace(lambda_min, lambda_max, num=num_bins)

        num_runs = eigenvalues.shape[0]
        cdf_output = np.zeros((num_runs, num_bins))

        for i in range(num_runs):
            for j in range(num_bins):
                x = grids[j]
                if weighted_by_self:
                    cdf_output[i, j] = (weights[i, :] * eigenvalues[i, :] * (eigenvalues[i, :] >= x)).sum()
                else:
                    cdf_output[i, j] = (weights[i, :] * (eigenvalues[i, :] >= x)).sum()
        cdf = np.mean(cdf_output, axis=0)
        normalization = cdf[0]
    else:
        raise NotImplemented()
        sorted_indices = np.argsort(eigenvalues, axis=1)
        eigenvalues = np.take_along_axis(eigenvalues, sorted_indices, axis=1)
        weights = np.take_along_axis(weights, sorted_indices, axis=1)

        x = np.arange(len(eigenvalues)) if rank_only else eigenvalues
        density = weights * eigenvalues if weighted_by_self else weights

        x = np.stack([x, x], axis=1).flatten()
        density = np.stack([density, np.zeros_like(density)], axis=1).flatten()





        normalization = cdf[-1]

    cdf = cdf / normalization
    return cdf, grids

def gaussian(x, x0, sigma_squared):
    return np.exp(-(x0 - x)**2 /
                  (2.0 * sigma_squared)) / np.sqrt(2 * np.pi * sigma_squared)

def effective_rank(X: Tensor, power=1):
    if power == 0.0:
        return min(X.shape[0], X.shape[1])
    if power != 1: 
        X = torch.linalg.matrix_power(X, power)
    return (X).trace() ** 2 / torch.trace(X.T @ X)
def effective_rank_for_asymmetric(X: Tensor):
    A = torch.matmul(X.T, X)
    trace_A = torch.linalg.matrix_norm(A, ord='nuc')
    trace_AA = torch.trace(torch.matmul(A.T, A))
    return (trace_A ** 2) / trace_AA

@torch.no_grad()
def effective_rank_scatter(module: nn.Module):
    def linear_layers(module: nn.Module):
        for name, l in module.named_modules():
            if isinstance(l, nn.Linear) and 'prototype' not in name:
                yield l
    return zip(*[(i, effective_rank_for_asymmetric(l.weight)) for i, l in enumerate(linear_layers(module))])

@torch.no_grad()
def effective_rank_scatter_of_prefix_product(module: nn.Module):
    def prefix_products(module: nn.Module):
        prefix: Tensor = None
        for name, l in module.named_modules():
            if isinstance(l, nn.Linear) and 'prototype' not in name:
                if prefix is None:
                    prefix = l.weight
                else:
                    prefix = l.weight @ prefix
                yield prefix
    return zip(*[(i, effective_rank_for_asymmetric(p)) for i, p in enumerate(prefix_products(module))])

@torch.no_grad()
def effective_rank_scatter_of_power(module: nn.Module, power=2):
    def powers(module: nn.Module):
        for name, l in module.named_modules():
            if isinstance(l, nn.Linear) and 'prototype' not in name:
                W = l.weight
                sigma: Tensor = torch.linalg.svdvals(W)
                yield (sigma ** power).diag()
    return zip(*[(i, effective_rank_for_asymmetric(p)) for i, p in enumerate(powers(module))])

@torch.no_grad()
def contribution_of_top_singular_values(module: nn.Module, top_ns: list[int], svdvals: list[Tensor]=None):
    def contributions(module: nn.Module):
        i = 0
        for name, l in module.named_modules():
            if isinstance(l, nn.Linear) and 'prototype' not in name:
                W = l.weight
                sigma: Tensor = torch.linalg.svdvals(W) if svdvals is None else svdvals[i]
                i += 1
                yield [sigma[:top_n].sum() / sigma.sum() for top_n in top_ns]
    indited_by_layer: list[list[Tensor]] = list(contributions(module))
    indited_by_topn: list[list[Tensor]] = list(zip(*indited_by_layer))
    return top_ns, [list(range(len(cs))) for cs in indited_by_topn], indited_by_topn

def singular_values(module: nn.Module):
    res: list[Tensor] = []
    for name, l in module.named_modules():
        if isinstance(l, nn.Linear) and 'prototype' not in name:
            res.append(torch.linalg.svdvals(l.weight))
    return res





def random_orthogonal_matrix(n, device):
    a = torch.randn(n, n, device=device)
    q, _ = torch.linalg.qr(a)
    return q

def orthogonal_initialization(model: nn.Module, epsilon=1):
    with torch.no_grad():
        for l in model.modules():
            if isinstance(l, nn.Linear):
                setattr(l, 'bias', None)
                torch.nn.init.orthogonal_(l.weight, gain=epsilon)
                assert l.weight.requires_grad
                # max_shape = max(l.weight.shape[0], l.weight.shape[1])
                # U = random_orthogonal_matrix(max_shape, l.weight.device)[:l.weight.shape[0], :l.weight.shape[1]]
                # l.weight.data.copy_(epsilon * U)

class HigherOrderDerivatives:
    """Compute directional derivatives of a loss to arbitrary order.

    Parameters
    ----------
    parameters:
        Taylor expansion point, a list/tuple of tensors. Inputs are never
        modified; a detached differentiable copy is used internally.
    loss_fn:
        Callable receiving one list of parameters and returning a scalar
        loss tensor.
    """

    def __init__(
        self,
        parameters: Sequence[Tensor],
        loss_fn: Callable[[List[Tensor]], Tensor],
    ) -> None:
        if not callable(loss_fn):
            raise TypeError("loss_fn must be callable")
        self.parameters = list(parameters)
        self.loss_fn = loss_fn
        for parameter in self.parameters:
            if not isinstance(parameter, Tensor):
                raise TypeError("every parameter must be a torch.Tensor")
            if not (parameter.is_floating_point() or parameter.is_complex()):
                raise TypeError("parameters must have floating or complex dtype")

    def _validate_and_get_batch_size(self, perturbations) -> Optional[int]:
        batch_size: Optional[int] = None
        if len(self.parameters) != len(perturbations):
            raise ValueError("parameters and perturbations must have equal length")
        for parameter, perturbation in zip(self.parameters, perturbations):
            if perturbation is None:
                continue
            if isinstance(perturbation, (float, int)):
                if float(perturbation) != 0.0:
                    raise ValueError("a numeric perturbation must be 0.0")
                continue
            if not isinstance(perturbation, Tensor):
                raise TypeError("perturbations must be tensors, None, or 0.0")
            shape = tuple(perturbation.shape)
            pshape = tuple(parameter.shape)
            if shape == pshape:
                continue
            if len(shape) == len(pshape) + 1 and shape[1:] == pshape:
                current_batch = shape[0]
                if current_batch < 1:
                    raise ValueError("batch dimension must be non-empty")
                if batch_size is None:
                    batch_size = current_batch
                elif batch_size != current_batch:
                    raise ValueError("all batched perturbations must share a batch size")
                continue
            raise ValueError(
                f"perturbation shape {shape} does not match parameter shape {pshape}"
            )
        return batch_size

    def _direction(self, perturbations, index: int) -> List[Optional[Tensor]]:
        """Return one (unbatched) direction, preserving parameter devices."""
        direction: List[Optional[Tensor]] = []
        for parameter, perturbation in zip(self.parameters, perturbations):
            if perturbation is None or isinstance(perturbation, (float, int)):
                direction.append(None)
                continue
            if tuple(perturbation.shape) == tuple(parameter.shape):
                direction.append(perturbation.detach())
            else:
                direction.append(perturbation[index].detach())
        return direction

    @staticmethod
    def _scalar_loss(value: Tensor) -> Tensor:
        if not isinstance(value, Tensor):
            raise TypeError("loss_fn must return a torch.Tensor")
        if value.numel() != 1:
            raise ValueError("loss_fn must return a scalar tensor")
        return value.reshape(())

    @torch.enable_grad()
    def _one_direction(self, direction: List[Optional[Tensor]], p_max: int) -> List[Tensor]:
        # Detaching avoids retaining the caller's graph and makes all
        # intermediate graphs eligible for collection after each order.
        theta = [p.detach().requires_grad_(True) for p in self.parameters]
        current = self._scalar_loss(self.loss_fn(theta))
        base = current.detach()
        active = [
            d is not None and bool(torch.any(d != 0))
            for d in direction
        ]
        terms: List[Tensor] = [base]
        if not any(active):
            terms.extend(torch.zeros_like(base) for _ in range(p_max))
            return terms
        for order in range(1, p_max + 1):
            grads = (torch.autograd.grad(
                current, theta, create_graph=order < p_max,
                allow_unused=True, retain_graph=order < p_max,
            ) if current.requires_grad else [None] * len(theta))
            contracted: Optional[Tensor] = torch.zeros_like(current.detach())
            for grad, delta, is_active in zip(grads, direction, active):
                if is_active and grad is not None:
                    piece = (grad * delta).sum()
                    contracted = contracted + piece
            terms.append(contracted.detach())
            current = contracted
        del theta, current
        return terms

    def compute(self, perturbations: Sequence[Union[Tensor, float, None]], p_max: int, include_factorial: bool = False) -> List[Tensor]:
        """Return order-0 through order-p_max terms."""
        if not isinstance(p_max, int) or isinstance(p_max, bool) or p_max < 1:
            raise ValueError("p_max must be a positive integer")
        batch_size = self._validate_and_get_batch_size(perturbations) or 1
        rows = [self._one_direction(self._direction(perturbations, i), p_max) for i in range(batch_size)]
        # Every row is graph-free; stacking does not retain autograd history.
        result = [torch.stack([row[k] for row in rows], dim=0) for k in range(p_max + 1)]
        if include_factorial:
            result[1:] = [value / math.factorial(k) for k, value in enumerate(result[1:], start=1)]
        return result

    __call__ = compute

    def forward(self, perturbations: Sequence[Union[Tensor, float, None]], p_max: int, include_factorial: bool = False) -> List[Tensor]:
        return self.compute(perturbations, p_max, include_factorial)

    def _random_direction(self, mask: Sequence[bool]) -> List[Optional[Tensor]]:
        """Sample a direction uniformly from the unit sphere."""
        direction: List[Optional[Tensor]] = []
        squared_norm: Optional[Tensor] = None
        for parameter, enabled in zip(self.parameters, mask):
            if not enabled:
                direction.append(None)
                continue
            noise = torch.randn_like(parameter)
            direction.append(noise)
            contribution = noise.abs().pow(2).sum()
            squared_norm = contribution if squared_norm is None else squared_norm + contribution
        if squared_norm is None or bool(squared_norm == 0):
            raise ValueError("at least one parameter must be enabled by mask")
        norm = squared_norm.sqrt()
        return [d / norm if d is not None else None for d in direction]

    def _random_directions(self, mask: Sequence[bool], count: int) -> List[Optional[Tensor]]:
        noises = [torch.randn((count, *p.shape), device=p.device, dtype=p.dtype) if enabled else None
                  for p, enabled in zip(self.parameters, mask)]
        norm_sq = None
        for noise in noises:
            if noise is not None:
                part = noise.abs().pow(2).reshape(count, -1).sum(1)
                norm_sq = part if norm_sq is None else norm_sq + part
        if norm_sq is None or bool(torch.any(norm_sq == 0)):
            raise ValueError("at least one parameter must be enabled by mask")
        norm = norm_sq.sqrt()
        return [noise / norm.reshape((-1,) + (1,) * (noise.ndim - 1)) if noise is not None else None
                for noise in noises]

    def generalized_traces(
        self,
        p_max: int,
        mask: Optional[Sequence[bool]] = None,
        max_steps: int = 100,
        min_steps: int = 1,
        batch_size: int = 1,
        tol: float = 1e-3,
        absolute: bool = True,
        include_factorial: bool = False,
    ) -> List[Tensor]:
        """Estimate mean absolute (or signed) directional derivatives.

        Each random direction is Gaussian noise normalized jointly over the
        parameters selected by ``mask``; this is uniform on the corresponding
        unit sphere. ``batch_size`` controls how many directions are generated
        between convergence checks. At least ``min_steps`` directions are
        evaluated, and sampling stops once ``max_steps`` is reached or every
        running mean changes by less than ``tol``.
        """
        if not isinstance(p_max, int) or isinstance(p_max, bool) or p_max < 1:
            raise ValueError("p_max must be a positive integer")
        if mask is None:
            mask = [True] * len(self.parameters)
        if len(mask) != len(self.parameters) or not all(isinstance(x, bool) for x in mask):
            raise ValueError("mask must be a list of bool with one entry per parameter")
        if not any(mask):
            raise ValueError("mask must enable at least one parameter")
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if not isinstance(min_steps, int) or min_steps < 1 or min_steps > max_steps:
            raise ValueError("min_steps must satisfy 1 <= min_steps <= max_steps")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if tol < 0:
            raise ValueError("tol must be non-negative")

        sums: Optional[List[Tensor]] = None
        previous: Optional[List[Tensor]] = None
        count = 0
        while count < max_steps:
            current_batch = min(batch_size, max_steps - count)
            values_batch = self.compute(self._random_directions(mask, current_batch), p_max, include_factorial)[1:]
            for sample in range(current_batch):
                values = [value[sample] for value in values_batch]
                if sums is None:
                    sums = [value.clone() for value in values]
                else:
                    sums = [total + value for total, value in zip(sums, values)]
                count += 1
            means = [total / count for total in sums]
            if count >= min_steps and previous is not None:
                relative = [
                    (current - old).abs() / (old.abs() + 1e-6)
                    for current, old in zip(means, previous)
                ]
                if all(bool(error <= tol) for error in relative):
                    break
            previous = [mean.clone() for mean in means]
        assert sums is not None
        result = [total / count for total in sums]
        result = [value.abs() for value in result] if absolute else result
        base = self.compute([None] * len(self.parameters), p_max, include_factorial)[0][0]
        return [base] + result