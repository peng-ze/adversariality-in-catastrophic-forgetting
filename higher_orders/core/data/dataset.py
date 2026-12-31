import torch
from torch.utils.data import Dataset
from torch import Tensor
import PIL
import numpy as np
import os
from torch.utils.data import DataLoader
from abc import abstractmethod
from typing import Any, Union, Callable
from dataclasses import dataclass, fields, field
from copy import copy, deepcopy
from math import sqrt
from .nlp_tasks import SST2Dataset

def classFromArgs(className, argDict, modifier: Callable=None, base_dict: dict=None, **kwargs):
    fieldSet = {f.name for f in fields(className) if f.init}
    if base_dict is not None:
        unfiltered_dict = {k: v for k, v in base_dict.items() if k in fieldSet}
        for k, v in argDict.items():
            if k in fieldSet:
                unfiltered_dict[k] = v 
    else:
        unfiltered_dict = argDict
    filteredArgDict = {k : v for k, v in unfiltered_dict.items() if k in fieldSet}

    for k, v in kwargs.items():
        if k in fieldSet:
            filteredArgDict[k] = v
    res = className(**filteredArgDict)
    if modifier is not None:
        res = modifier(res)
    return res

class_incremental_task = 'class'
domain_incremental_task = 'domain'

@dataclass
class TaskConfig:
    name: str
    input_type: str
    output_type: str
    increment_type: str
    data_root: str
    num_classes: int
    task_num: int
    init_cls_num: int
    inc_cls_num: int
    batch_size: int
    validation_size: int
    cls_map: Any = None
    transform: Any = None
    single_num_classes: int = None
    class_space_size: int = None
    predefined_class_map_index: int = None
    random_rotate: bool = False
    random_rotate_strength: float = 1.0
    random_rotate_patch_size: int = None
    whitened: bool = False
    uniform_phi: bool = False
    target_scaling: float = 1.0
    rank: int = None
    kwargs: dict = field(default_factory=lambda: {}) 
    debug: bool = False
    phi_scaling: float = None

    def __post_init__(self):
        self.rank = int(self.rank) if self.rank is not None and self.rank != 'null' and self.rank != 'None' else None
        if isinstance(self.phi_scaling, bool):
            self.phi_scaling = 2.0 if self.phi_scaling else None

    def get_predefined_class_map(self):
        from .data import transform_classes
        if self.predefined_class_map_index is None or self.predefined_class_map_index < 0:
            return None
        transform_class = transform_classes[self.name]
        return transform_class.get_predefined_class_map(self.predefined_class_map_index)
        
class RandomRotator:
    def __init__(self, strength: float=1.0, patch_size: int=None, activated=True):
        self.patch_size = patch_size
        self.strength = strength
        self.activated = activated

    def _orthogonal_interpolation(self, othogonal_matrix: torch.Tensor):
        from scipy import linalg
        logarithm = linalg.logm(othogonal_matrix.cpu().numpy())
        scaled_logarithm = logarithm * self.strength
        res = torch.tensor(linalg.expm(scaled_logarithm).real, device=othogonal_matrix.device).type(torch.get_default_dtype())

        print((res @ res.transpose(0, 1) - torch.eye(res.shape[0], device=res.device)).norm()**2)
        print(res)
        print(res @ res.transpose(0,1))

        return res

    def _random_othogonal(self, dim: int, device):
        if not hasattr(self, '_orthogonal_cache'):
            self._orthogonal_cache: dict[tuple, torch.Tensor] = {}

        cache_key = (dim,)
        if cache_key not in self._orthogonal_cache:
            # print(f"new rotation for task {task_id}")
            q, _ = torch.linalg.qr(torch.randn(dim, dim, device=device))
            random_signs = torch.randint(0, 2, (1, q.shape[-1]), device=device) * 2 - 1
            q = q * random_signs
            if self.strength != 1.0:
                q = self._orthogonal_interpolation(q)
            self._orthogonal_cache[cache_key] = q
        # else:
            # print(f"using old rotation for task {task_id}")
        if device != self._orthogonal_cache[cache_key].device:
            self._orthogonal_cache[cache_key] = self._orthogonal_cache[cache_key].to(device)
        return self._orthogonal_cache[cache_key]

    def _patchify(self, X: torch.Tensor):
        patches = X.unflatten(-2, [-1, abs(self.patch_size)]).unflatten(-1, [-1, abs(self.patch_size)])
        if self.patch_size > 0:
            patches = patches.permute(0, 2, 4, 1, 3, 5)
        else:
            patches = patches.permute(0, 3, 5, 1, 2, 4)
        return patches
    def _unpatchify(self, Z: torch.Tensor):
        if self.patch_size > 0:
            patches = Z.permute(0, 3, 1, 4, 2, 5)
        else:
            patches = Z.permute(0, 3, 4, 1, 5, 2)

        patches = patches.flatten(-2, -1).flatten(-3, -2)
        return patches

    
    def _random_rotate_inner(self, X: torch.Tensor):
        flattened_x = X.flatten(1)
        return torch.matmul(flattened_x, self._random_othogonal(flattened_x.shape[1], device=flattened_x.device).T).view_as(X)

    def random_rotate(self, X: Tensor):
        if self.patch_size is not None and self.patch_size != 0:
            patch_size = self.patch_size 
            patches = self._patchify(X)
            rotated_patches = self._random_rotate_inner(patches.flatten(0, -4)).view_as(patches)
            rotated_X = self._unpatchify(rotated_patches)
            assert rotated_X.shape == X.shape, (X.shape, rotated_X.shape)
            if self.strength == 0.0:
                assert (rotated_X - X).norm() < 1e-3, (rotated_X - X).norm()
            return rotated_X
        else:
            return self._random_rotate_inner(X)

    def potential_random_rotate(self, batch):
        if self.activated:
            X = batch['image']
            batch['image'] = self.random_rotate(X)
            if self.strength == 0.0:
                assert (X - batch['image']).norm() < 1e-3, (batch['image'] - batch['image']).norm()
        return batch


class Whitener:
    def __init__(self, dataset: Dataset, num_classes: int, device: torch.device, target_scaling: float=1.0, uniform_phi: bool=False, rank: int=None) -> None:
        self.device = device
        self.num_classes = num_classes
        self.dataset = dataset
        self.uniform_phi = uniform_phi
        self.rank = rank
        self.preconditioner, self.k, self.deviation, self.noises, self.weight = self._init_preconditioning(target_scaling)

    @staticmethod
    def equalize_nonzero_singular_values(weight, rank=None):
        """Keep both singular subspaces and Frobenius norm; flatten only the nonzero spectrum."""
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
        tolerance = s.max() * max(weight.shape) * torch.finfo(weight.dtype).eps
        numerical_rank = int((s > tolerance).sum())
        if numerical_rank == 0:
            raise ValueError('Cannot equalize the spectrum of a zero Phi')
        if rank is not None and rank > 0 and rank != numerical_rank:
            raise ValueError(f'Configured rank {rank} differs from Phi rank {numerical_rank}')
        scale = s.square().sum().div(numerical_rank).sqrt()
        return ((u[:, :numerical_rank] * scale) @ vh[:numerical_rank]).to(weight)

    def _init_preconditioning(self, target_scaling):
        if isinstance(self.dataset[0], dict) and 'regression' in self.dataset[0]:
            Xs, Ys = zip(*[(d["image"].flatten(), d["regression"]) for d in self.dataset])
            Y = torch.stack(Ys, dim=1).to(self.device)
        else:
            Xs, Ys = zip(*[(d["image"].flatten(), d["label"]) for d in self.dataset])
            Ys = torch.tensor(Ys, device=self.device)
            Y = torch.nn.functional.one_hot(Ys, num_classes=self.num_classes).type_as(Xs[0]).T.to(self.device) * target_scaling
        X = torch.stack(Xs, dim=1).to(self.device)
        noises = torch.randn_like(X) * 0.01 
        X =  noises + X
        assert Y.shape == torch.Size((self.num_classes, X.shape[1])), (Y.shape, [self.num_classes, X.shape[1]])
        XXT = X @ X.T
        eigvals, eigvecs = torch.linalg.eigh(XXT)
        eigvals: Tensor
        eigvecs: Tensor
        print("Minimum singular value of X X^T", eigvals.abs().min())
        inv_sqrt_eigvals = torch.sqrt(1.0 / eigvals)
        preconditioner = eigvecs @ torch.diag(inv_sqrt_eigvals) @ eigvecs.T

        self.average_norm = X.norm(dim=0).square().mean().sqrt()


        preconditioned_X = preconditioner @ X

        print("Norm of preconditioned X:", preconditioned_X.norm(dim=0).mean())

        W: Tensor = Y @ preconditioned_X.T # W = Y X^T minimizes the MSE loss
        if self.uniform_phi:
            W = self.equalize_nonzero_singular_values(W, self.rank)
            print('Phi nonzero singular values equalized; Frobenius norm and rank preserved')
        Y_hat = W @ preconditioned_X 

        effective_rank_W =  torch.linalg.matrix_norm(W, ord='nuc') ** 2 / (W.T @ W).trace()
        print(f"Effective rank of W: {effective_rank_W}, when target_scaling = {target_scaling}")

        preconditioned_Phi = Y_hat @ preconditioned_X.T
        Phi_Phi_T = preconditioned_Phi @ preconditioned_Phi.T

        print("preconditioned X X^T:", preconditioned_X @ preconditioned_X.T)

        k = Phi_Phi_T.trace() / self.num_classes
        k = (torch.linalg.matrix_norm(Phi_Phi_T, ord=-2) + torch.linalg.matrix_norm(Phi_Phi_T, ord=2)) / 2


        deviation = float(torch.linalg.norm(Phi_Phi_T - k * torch.eye(self.num_classes, device=Phi_Phi_T.device), ord=2)) / k # || Phi Phi^T - I ||_2
        print(f"|| Phi Phi^T / {k} - I ||₂ <= {deviation}")


        return preconditioner, k, deviation, noises, W

    @torch.no_grad()
    def __call__(self, batch):
        Xs: Tensor = batch['image']
        indices = batch['index']
        if self.preconditioner.device != Xs.device:
            Xs = Xs.to(self.preconditioner.device)
        batch['image'] = (self.preconditioner @ (Xs.flatten(1).T + self.noises[:, indices])).T.reshape(Xs.shape) * self.average_norm
        batch['regression'] = (self.weight @ batch['image'].flatten(1).T).T
        return batch
    def get_Phi(self):
        return self.weight 

_whitener: Whitener = None

def linear_regression(dataset: Dataset, device, num_classes=None):
    if num_classes is None:
        num_classes = int(max(s['label'].max() for s in dataset)) + 1
    if isinstance(dataset[0], dict) and 'regression' in dataset[0]:
        Xs, Ys = zip(*[(d["image"].flatten(), d["regression"]) for d in dataset])
        Y = torch.stack(Ys, dim=1).to('cuda')
    else:
        Xs, Ys = zip(*[(d["image"].flatten(), d["label"]) for d in dataset])
        Ys = torch.tensor(Ys, device='cuda')
        Y = torch.nn.functional.one_hot(Ys, num_classes=num_classes).type_as(Xs[0]).T.to('cuda')
    X = torch.stack(Xs, dim=1).cuda()

    return (Y @ torch.pinverse(X)).to(device)

class TaskDataLoader(DataLoader):
    class _IteratorWithRotation:
        def __init__(self, task_loader: 'TaskDataLoader', iterator, phi_scaling=None):
            self.parent = task_loader
            self.iterator = iterator
            self.phi_scaling = phi_scaling

            if self.phi_scaling:
                print("Phi will by scaled by", self.phi_scaling)
            if self.parent.random_rotator.activated:
                print("Inputs will be rotated")

        def _potential_whiten(self, batch: dict[str, Tensor]):
            if self.parent.whitener is not None:
                batch = self.parent.whitener(batch)
            else:
                if 'regression' not in batch:
                    batch['regression'] = (self.parent.unwhitened_regressor @ batch['image'].to(self.parent.unwhitened_regressor.device).flatten(1).T).T
                for k in ['target', 'label', 'regression']:
                    if k in batch:
                        batch[k] = batch[k] * self.parent.task_config.target_scaling
            if self.phi_scaling and 'regression' in batch:
                batch['regression'] = self.phi_scaling * batch['regression']
            return {
                k: (v.to(self.parent.device) if hasattr(v, 'to') else v) for k, v in batch.items()
            }

        def _random_rotate_collate_fn(self, batch: dict[str, Tensor]):
            if self.parent.device is not None:
                batch['image'] = batch['image'].to(self.parent.device)
            return self.parent.random_rotator.potential_random_rotate(batch)

        def __next__(self):
            batch = next(self.iterator)
            batch = self._random_rotate_collate_fn(self._potential_whiten(batch))
            # A task-spectrum intervention must change sampled targets and the HVP target together.
            if getattr(self.parent, 'target_override', None) is not None:
                batch['regression'] = batch['image'].flatten(1) @ self.parent.target_override.mT
            return batch

    def __init__(self, dataset, batch_size = 1, shuffle = None, sampler = None, batch_sampler = None, num_workers = 0, collate_fn = None, pin_memory = False, drop_last = False, timeout = 0, worker_init_fn = None, multiprocessing_context=None, generator=None, *, prefetch_factor = None, persistent_workers = False, pin_memory_device = "", task_config: TaskConfig=None, device=None, whitener: Whitener=None, num_classes=None):
        super().__init__(dataset, batch_size, shuffle, sampler, batch_sampler, num_workers, collate_fn, pin_memory, drop_last, timeout, worker_init_fn, multiprocessing_context, generator, prefetch_factor=prefetch_factor, persistent_workers=persistent_workers, pin_memory_device=pin_memory_device)
        assert not pin_memory
        self.task_config = task_config
        self.random_rotator = RandomRotator(self.task_config.random_rotate_strength, patch_size=self.task_config.random_rotate_patch_size, activated=self.task_config.random_rotate)
        self.device = device
        self.whitener = whitener
        if self.whitener is None:
            self.unwhitened_regressor = linear_regression(dataset, device, num_classes=num_classes)
            assert not self.unwhitened_regressor.isnan().any()
        self.phi_scaling = task_config.phi_scaling

    def __iter__(self):
        iterator = super().__iter__()
        return self._IteratorWithRotation(self, iterator, self.phi_scaling)
    def get_effective_Phi(self):
        if getattr(self, 'target_override', None) is not None:
            return self.target_override
        phi = self.get_Phi()
        if self.phi_scaling:
            phi = phi * self.phi_scaling
        if self.random_rotator.activated:
            phi = phi @ self.random_rotator._random_othogonal(phi.shape[-1], phi.device).mT
        return phi

    def set_target_spectrum(self, scale=1., power=1., rank=None):
        if scale == 1. and power == 1.:
            return
        assert self.whitener is not None and scale > 0 and power >= 0
        phi = self.get_effective_Phi()
        u, s, vh = torch.linalg.svd(phi, full_matrices=False, driver='gesvd' if phi.is_cuda else None)
        count = rank if rank is not None else int((s > s[0] * 1e-6).sum())
        spectrum = s[:count].pow(power)
        spectrum = spectrum / spectrum.norm() * s[:count].norm() * scale
        self.target_override = (u[:, :count] * spectrum) @ vh[:count]

    def get_Phi(self):
        try:
            return self.whitener.get_Phi()
        except:
            res = self.dataset.get_Phi()
            if res is not None:
                res = res.to(self.device) * self.task_config.target_scaling
            return res

class ContinualDatasets:
    def __init__(self, mode, num_classes, task_num, init_cls_num, inc_cls_num, data_root, cls_map, trfms, batchsize, task_config: TaskConfig=None, other_args=None):
        self.mode = mode
        self.task_num = task_num
        self.init_cls_num = init_cls_num
        self.inc_cls_num = inc_cls_num
        self.data_root = data_root
        self.cls_map = cls_map
        self.trfms = trfms
        self.dataloaders: list[TaskDataLoader] = []
        self.batchsize = batchsize
        self.num_classes = num_classes
        self.task_config = task_config
        self.kwargs = other_args if other_args is not None else {}

        self.create_loaders()

    def __len__(self):
        return len(self.dataloaders)

    def create_loaders(self):
        for i in range(self.task_num):
            if self.task_config.increment_type == class_incremental_task:
                start_idx = 0 if i == 0 else (self.init_cls_num + (i-1) * self.inc_cls_num)
                end_idx = start_idx + (self.init_cls_num if i ==0 else self.inc_cls_num)
            elif self.task_config.increment_type == domain_incremental_task:
                start_idx = 0
                end_idx = len(self.cls_map)
            else:
                raise NotImplementedError(f"Increment type {self.task_config.incremental_type} not implemented")
            task_config = copy(self.task_config)
            task_config.single_num_classes = task_config.init_cls_num if i == 0 else task_config.inc_cls_num
            dataset = single_dataset_factory(self.data_root, self.mode, self.cls_map, start_idx, end_idx, self.trfms, increment_type=self.task_config.increment_type, target_trfms=RankReducer(self.task_config.rank), **self.kwargs)
            if task_config.whitened:
                global _whitener
                if _whitener is None:
                    _whitener = Whitener(dataset, task_config.num_classes, torch.device('cuda'), target_scaling=self.task_config.target_scaling,
                                         uniform_phi=task_config.uniform_phi, rank=task_config.rank)
                if _whitener.uniform_phi != task_config.uniform_phi:
                    raise ValueError('Shared Whitener has a different uniform_phi setting')
                whitener = _whitener
            else:
                whitener = None

            self.dataloaders.append(TaskDataLoader(
                dataset,
                shuffle = True,
                batch_size = self.batchsize,
                drop_last = False,
                num_workers=8,
                task_config=task_config,
                whitener=whitener,
                device='cuda',
                persistent_workers=True,
                num_classes=task_config.num_classes
            ))
        # for task_idx, d in enumerate(self.dataloaders):
            # d.total_num_classes = self.num_classes
            # d.single_num_classes =  self.init_cls_num if task_idx == 0 else self.inc_cls_num
            # d.name = self.name

    def get_loader(self, task_idx, mode=None) -> Union[TaskDataLoader, list[TaskDataLoader]]:
        assert task_idx >= 0 and task_idx < self.task_num
        mode = mode if mode is not None else self.mode 
        if mode == 'train':
            return self.dataloaders[task_idx]
        else:
            return self.dataloaders[:task_idx+1]

    def get_random_rotators(self):
        return [d.random_rotator for d in self.dataloaders]
        
class MultiContinualDatasets:
    def __init__(self, mode, task_configs: dict[str, TaskConfig], for_hessian=False, random_rotators: list[RandomRotator]=None):
        for k, v in task_configs.items():
            if isinstance(v, dict):
                task_configs[k] = classFromArgs(TaskConfig, v, name=k) 

        self.mode = mode
        self.task_configs = task_configs
        self.continual_datasets = [
            ContinualDatasets(
                self.mode,
                num_classes=v.num_classes,
                task_num=v.task_num,
                init_cls_num=v.init_cls_num,
                inc_cls_num=v.inc_cls_num,
                data_root=v.data_root,
                cls_map=v.cls_map,
                trfms=v.transform,
                batchsize=v.validation_size if for_hessian else v.batch_size,
                task_config=v,
                other_args=v.kwargs
            )
            for k, v in self.task_configs.items()
        ]
        init_dataloader: TaskDataLoader = self.continual_datasets[0].dataloaders[0]
        if not init_dataloader.task_config.debug:
            init_dataloader.random_rotator.activated = False
            init_dataloader.phi_scaling = None 
        else:
            init_dataloader.random_rotator.activated = init_dataloader.task_config.random_rotate 
            init_dataloader.phi_scaling = init_dataloader.task_config.phi_scaling

        if random_rotators is not None:
            i = 0
            for c in self.continual_datasets:
                for d in c.dataloaders:
                    d.random_rotator = random_rotators[i]
                    i += 1
        
    def find_dataset(self, task_idx) -> tuple[int, int]:
        l = 0
        for i, d in enumerate(self.continual_datasets):
            if l <= task_idx and task_idx < l + len(d):
                return i, task_idx - l
            l += len(d)
    
    def get_loader(self, task_idx, mode=None):
        mode = mode if mode is not None else self.mode 
        dataset_id, local_task_id = self.find_dataset(task_idx)
        if mode == 'train':
            return self.continual_datasets[dataset_id].get_loader(local_task_id, mode="train")
        else:
            return sum([d.dataloaders for d in self.continual_datasets[:dataset_id]], []) + self.continual_datasets[dataset_id].get_loader(local_task_id, mode="test")

    def get_random_rotators(self):
        return sum([d.get_random_rotators() for d in self.continual_datasets], [])


    
class SingleDataset(Dataset):
    def __init__(self, data_root, mode, cls_map, start_idx, end_idx, trfms, increment_type: str, target_trfms=None, **kwargs):
        super().__init__()
        self.data_root = data_root
        self.mode = mode
        self.cls_map = cls_map

        if increment_type == class_incremental_task:
            self.start_idx = start_idx
            self.end_idx = end_idx
        else:
            self.start_idx = 0
            self.end_idx = len(cls_map)
        
        self.trfms = trfms
        self.target_trfms = target_trfms if target_trfms is not None else (lambda y:y)
        self.increment_type = increment_type

        self._init_datalist(**kwargs)

    
    @abstractmethod
    def __len__(self,):
        pass

    @abstractmethod
    def _init_datalist(self):
        pass

    @abstractmethod
    def __getitem__(self, index) -> dict[str, Any]:
        pass

class DirectorySingleDataset(SingleDataset):
    def _init_datalist(self):
        imgs, labels = [], []
        for id in range(self.start_idx, self.end_idx):
            # print(id, self.cls_map[id])
            img_list = [self.cls_map[id] + '/' + pic_path for pic_path in os.listdir(os.path.join(self.data_root, self.mode, self.cls_map[id]))]
            imgs.extend(img_list)
            labels.extend([self.target_trfms(id) for _ in range(len(img_list))])

        self.images = imgs
        self.labels = labels

        return imgs, labels

    def __len__(self,):
        return len(self.labels)

    def __getitem__(self, idx):
        if isinstance(self.images[idx], str):
            img_path = self.images[idx]
            self.images[idx] = PIL.Image.open(os.path.join(self.data_root, self.mode, img_path)).convert("RGB")

        label = self.target_trfms(self.labels[idx])
        image = self.trfms(self.images[idx])
        return {"image": image, "label": label,"index": idx}

class WrapperSingleDataset(SingleDataset):
    def _init_datalist(self, **kwargs):
        from torchvision.datasets import MNIST, CIFAR10, CIFAR100
        if 'mnist' in self.data_root.lower():
            full_data = MNIST(self.data_root, train=(self.mode == 'train'), transform=self.trfms, target_transform=self.target_trfms, download=True, **kwargs) 
        elif 'cifar10' == self.data_root.lower().split('/')[-1]:
            full_data = CIFAR10(self.data_root, train=(self.mode == 'train'), transform=self.trfms, target_transform=self.target_trfms, download=True, **kwargs)
        elif 'cifar100' == self.data_root.lower().split('/')[-1]:
            full_data = CIFAR100(self.data_root, train=(self.mode == 'train'), transform=self.trfms, target_transform=self.target_trfms, download=True, **kwargs)
        elif self.data_root.lower() == 'diagonal':
            full_data = DiagonalDataset(len(self.cls_map), len(self.cls_map), int(6e4), input_distribution='normal', image_size=int(sqrt(len(self.cls_map))), transform=self.trfms, target_transform=self.target_trfms) 
        elif 'sst' in self.data_root.lower().split('/')[-1]:
            full_data = SST2Dataset(
                split=self.mode,
                transform=self.trfms,
                **kwargs,
            ) 
        else:
            raise NotImplementedError()
        classes = [self.cls_map[i] for i in range(self.start_idx, self.end_idx)]
        indices = [i for i, label in enumerate(self.target_trfms(full_data.targets)) if label in classes]
        inv_classes = {self.cls_map[k]: k for k in range(self.start_idx, self.end_idx)}
        self._full_dataset = full_data
        self.images = list(indices) 
        self.labels = np.array([inv_classes[l] for l in np.array(self.target_trfms(full_data.targets))[indices]])
        
    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        fetched = self._full_dataset[self.images[index]]
        if isinstance(fetched, tuple):
            X, _ = fetched
            Y = self.labels[index]
            return {
                "image": X,
                "label": Y,
                "index": index
            }
        elif isinstance(fetched, dict):
            fetched['index'] = index
            return fetched
        else:
            raise NotImplementedError(f"Unknown data type {type(fetched)}")

    def get_Phi(self):
        try:
            return self._full_dataset.get_Phi()
        except:
            return None

    
class DiagonalDataset(Dataset):
    def __init__(self, input_dim: int, output_dim: int, sample_number: int, scaling: float=1, storage_device='cpu', condition_number=1.0, rank=None, input_distribution='uniform', input_scaling=1.0, transform=None, target_transform=None, image_size=None,):
        """
            (Possibly scaled) whitened input with diagonal ground truth.

            `rank=None` means full rank
        """
        super().__init__()
        self.storage_device = storage_device
        self.sample_number = sample_number
        self.scaling = scaling
        self.shape = (output_dim, input_dim)
        self.condition_number = condition_number 
        if rank is None:
            self.rank = min(*self.shape)
        else:
            self.rank = rank
        self.input_distribution = input_distribution
        self.input_scaling = input_scaling
        self.transform = transform
        self.target_transform = target_transform

        self.ground_truth = self._generate_ground_truth()
        self.inputs = self._generate_inputs()
        self.regressions = self.ground_truth @ self.inputs

        if image_size is None:
            self.images = self.inputs.T.unsqueeze(dim=1).unsqueeze(dim=-1) # image-like shape: [sample, channel=1, height, width=1]
            self.image_size = self.images.shape[-2:]
        else:
            if isinstance(image_size, int):
                image_size = (image_size, image_size)
            self.images = self.inputs.T.unsqueeze(dim=1).unflatten(dim=-1, sizes=image_size)
            self.image_size = image_size
        
        self.labels = self.regressions.T
        self.targets = self.labels
    

    def _generate_ground_truth(self):
        ground_truth = torch.eye(*self.shape, device=self.storage_device)
        if self.rank < min(*self.shape):
            ground_truth[self.rank:, self.rank:] = 0
        if self.condition_number != 1.0:
            k = 1 / (self.condition_number ** (1/(self.rank - 1)))
            for i in range(1, self.rank):
                ground_truth[i, i] = k ** i
        ground_truth = ground_truth * self.scaling
        return ground_truth
    def _generate_inputs(self):
        """
            Each sample corresponds to a column
        """
        if self.input_distribution.lower() == 'uniform':
            generator = (lambda shape: (torch.rand(shape, device=self.storage_device) * 2 - 1))
        elif self.input_distribution.lower() == 'normal':
            generator = (lambda shape: torch.randn(shape, device=self.storage_device))
        elif self.input_distribution.lower() == 'coordinates':
            assert self.sample_number % self.shape[1] == 0
            generator = (lambda shape: torch.eye(self.shape[1], device=self.storage_device).unsqueeze(dim=-1).expand(-1, -1, shape[1] // self.shape[1]).flatten(-2, -1))
        else:
            raise NotImplementedError(f"Input distribution {self.input_distribution} not implemented")
        return self._whiten(generator((self.shape[1], self.sample_number))) * self.input_scaling
        
    def _whiten(self, inputs: Tensor):
        """
            Making X X^T = I and keeping the data as closer to their original as possible.
            Each sample is expected to correspond to a column.
        """
        X = inputs

        XXT = X @ X.T
        eigvals, eigvecs = torch.linalg.eigh(XXT)
        eigvals: Tensor
        eigvecs: Tensor
        inv_sqrt_eigvals = torch.sqrt(1.0 / eigvals)
        preconditioner = eigvecs @ torch.diag(inv_sqrt_eigvals) @ eigvecs.T

        preconditioned_X = preconditioner @ X

        rescaling = X.norm(dim=0) / preconditioned_X.norm(dim=0)

        return preconditioned_X * rescaling

    def __len__(self):
        return self.sample_number

    def __getitem__(self, index):
        X = self.images[index]
        Y = self.labels[index]

        if self.transform is not None:
            X = self.transform(X)
        if self.target_transform is not None:
            Y = self.target_transform(Y)

        return {
            "image": X,
            "label": Y,
            "regression": Y,
            "index": index
        }
    def get_Phi(self):
        return self.ground_truth

def single_dataset_factory(data_root, *args, **kwargs):
    if 'mnist' in data_root.lower() or 'cifar10' == data_root.lower().split('/')[-1] or 'cifar100' == data_root.lower().split('/')[-1] or 'sst' in data_root.lower() or data_root.lower() == 'diagonal':
        return WrapperSingleDataset(data_root, *args, **kwargs)
    else:
        return DirectorySingleDataset(data_root, *args, **kwargs)

    
    

class BatchData(Dataset):
    def __init__(self, images, labels, input_transform=None):
        self.images = images
        self.labels = labels
        self.input_transform = input_transform

    def __getitem__(self, index):
        image = self.images[index]
        image = PIL.Image.fromarray(np.uint8(image))
        label = self.labels[index]
        if self.input_transform is not None:
            image = self.input_transform(image)
        label = torch.LongTensor([label])
        return image, label

    def __len__(self):
        return len(self.images)


class Exemplar:
    def __init__(self, max_size, total_cls):
        self.val = {}
        self.train = {}
        self.cur_cls = 0
        self.max_size = max_size
        self.total_classes = total_cls

    def update(self, cls_num, train, val):
        train_x, train_y = train
        val_x, val_y = val
        assert self.cur_cls == len(list(self.val.keys()))
        assert self.cur_cls == len(list(self.train.keys()))
        cur_keys = list(set(val_y))
        self.cur_cls += cls_num
        total_store_num = self.max_size / self.cur_cls if self.cur_cls != 0 else self.max_size
        train_store_num = int(total_store_num * 0.9)
        val_store_num = int(total_store_num * 0.1)
        for key, value in self.val.items():
            self.val[key] = value[:val_store_num]
        for key, value in self.train.items():
            self.train[key] = value[:train_store_num]

        for x, y in zip(val_x, val_y):
            if y not in self.val:
                self.val[y] = [x]
            else:
                if len(self.val[y]) < val_store_num:
                    self.val[y].append(x)
        assert self.cur_cls == len(list(self.val.keys()))
        for key, value in self.val.items():
            assert len(self.val[key]) == val_store_num

        for x, y in zip(train_x, train_y):
            if y not in self.train:
                self.train[y] = [x]
            else:
                if len(self.train[y]) < train_store_num:
                    self.train[y].append(x)
        assert self.cur_cls == len(list(self.train.keys()))
        for key, value in self.train.items():
            assert len(self.train[key]) == train_store_num

    def get_exemplar_train(self):
        exemplar_train_x = []
        exemplar_train_y = []
        for key, value in self.train.items():
            for train_x in value:
                exemplar_train_x.append(train_x)
                exemplar_train_y.append(key)
        return exemplar_train_x, exemplar_train_y

    def get_exemplar_val(self):
        exemplar_val_x = []
        exemplar_val_y = []
        for key, value in self.val.items():
            for val_x in value:
                exemplar_val_x.append(val_x)
                exemplar_val_y.append(key)
        return exemplar_val_x, exemplar_val_y

    def get_cur_cls(self):
        return self.cur_cls

class RankReducer:
    def __init__(self, rank:int=None):
        self.rank = rank
    def __call__(self, y: Tensor|int):
        if self.rank is None:
            return y
        if self.rank < 0:
            return y

        
        if isinstance(y, Tensor):
            if y.dtype == torch.float32 or y.dtype == torch.float64:
                yy = y.clone()
                yy[:,self.rank:] = 0
                return yy
            else:
                assert y.dtype == torch.int64 or y.dtype == torch.int32, f"Unsupported dtype {y.dtype} for rank reduction"
                res = y.remainder(self.rank)
                print(y, res)
                return res
        else:
            assert isinstance(y, int)
            return y % self.rank
