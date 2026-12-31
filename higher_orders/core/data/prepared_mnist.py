"""Reuse one whitened MNIST cache across old checkpoints and paired new tasks.

The batches still pass through the original TaskDataLoader and trainer. The
cache stores the original Whitener's regression problem, not synthetic labels.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .dataset import TaskConfig, TaskDataLoader, classFromArgs
from .dln_target import add_nonprincipal_target


class PreparedDataset(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return {'image': self.images[index].reshape(1, 28, 28), 'label': self.labels[index]}


class PreparedWhitener:
    def __init__(self, phi, average_norm2, uniform_spectrum=False):
        self.weight = phi
        if uniform_spectrum:
            # Preserve rank, singular subspaces, and Frobenius scale. Apply this
            # before either old or new labels are generated, not only in theory.
            u,s,vh = torch.linalg.svd(phi.double(),full_matrices=False)
            keep = s > s.max()*max(phi.shape)*torch.finfo(phi.dtype).eps
            if not keep.any():
                raise ValueError("Cannot whiten the spectrum of a zero target")
            self.weight = ((u[:,keep]*s[keep].square().mean().sqrt())@vh[keep]).to(phi)
        self.average_norm = phi.new_tensor(average_norm2).sqrt()

    def get_Phi(self):
        return self.weight

    def __call__(self, batch):
        batch['image'] = batch['image'].to(self.weight)
        batch['regression'] = batch['image'].flatten(1) @ self.weight.mT
        return batch


class PreparedLoaders:
    def __init__(self, loaders, mode):
        self.dataloaders, self.mode = loaders, mode

    def get_loader(self, task_idx, mode=None):
        return self.dataloaders[task_idx] if (mode or self.mode) == 'train' else self.dataloaders[:task_idx + 1]


def prepared_mnist_loaders(config, device):
    directory = Path(config['dln_data_cache'])
    cache = torch.load(directory / 'data.pt', map_location='cpu', weights_only=False)
    metadata = json.loads((directory / 'preparation.json').read_text())
    raw = (Path(config['tasks']['mnist']['data_root']) / 'MNIST/raw/train-labels-idx1-ubyte').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == metadata['labels_sha256'], 'Different MNIST labels'
    rank = config['tasks']['mnist']['rank']
    digits = np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int64)
    inverse = {digit: index for index, digit in enumerate(metadata['predefined_class_map'])}
    labels = torch.tensor([inverse[int(digit) % rank] for digit in digits])
    dataset = PreparedDataset(cache['images'], labels)
    whitener = PreparedWhitener(cache['targets'][rank].to(device=device, dtype=torch.get_default_dtype()), metadata['average_norm2'],
                                uniform_spectrum=bool(config.get('dln_uniform_phi',False)))
    generator = torch.Generator().manual_seed(config['dln_new_seed'])
    q, rr = torch.linalg.qr(torch.randn(784, 784, generator=generator, dtype=torch.float64))
    q = q * torch.diagonal(rr).sign()[None, :]
    q = q.to(device=device, dtype=whitener.weight.dtype)
    extended_target = None
    if config['dln_task'] == 'spectral_extension':
        # Controlled rank-(r+1) MNIST-derived regression task. Across scales only
        # this extra singular value changes; its two singular vectors stay fixed.
        phi = whitener.weight.double()
        u, s, vh = torch.linalg.svd(phi, full_matrices=False, driver='gesvd' if phi.is_cuda else None)
        up, vp = u[:, :rank], vh[:rank].mT
        generator.manual_seed(config['dln_new_seed'] + 1)
        qout, rr = torch.linalg.qr(torch.randn(784, 784, generator=generator, dtype=torch.float64))
        qout = (qout * torch.diagonal(rr).sign()[None, :]).to(device)
        raw = qout @ phi @ q.double().mT
        raw = raw - up @ (up.mT @ raw)
        raw = raw - (raw @ vp) @ vp.mT
        un, _, vn = torch.linalg.svd(raw, full_matrices=False, driver='gesvd' if raw.is_cuda else None)
        extended_target = (phi + config['dln_extra_mode_scale'] * s[0] * un[:, :1] @ vn[:1]).to(whitener.weight)
        q = torch.eye(784, device=device, dtype=whitener.weight.dtype)
    elif config['dln_task'] != 'rotated':
        raise ValueError('dln_task must be rotated or spectral_extension')
    principal_angle = config.get('dln_principal_rotation_angle', 0.)
    selected_scale = config.get('dln_selected_spectrum_scale', 1.)
    channel_scales = {}
    for entry in config.get('dln_channel_scales', '').split(','):
        if not entry.strip():
            continue
        channel, multiplier = entry.split(':')
        channel, multiplier = int(channel), float(multiplier)
        assert 0 <= channel < rank and np.isfinite(multiplier) and multiplier > 0
        assert channel not in channel_scales, 'Repeated target spectral channel'
        channel_scales[channel] = multiplier
    selected_control = principal_angle != 0. or selected_scale != 1. or bool(channel_scales)
    if selected_control:
        assert config['dln_task'] == 'rotated' and config['dln_rotation_angle'] >= 0
    if config['dln_rotation_angle'] >= 0:
        # A real orthogonal rotation in old/new input planes; singular values stay unchanged.
        # The selected-mode control uses double precision to share the same
        # MNIST singular-vector basis with its reduced-space screening.
        phi = whitener.weight.double() if selected_control else whitener.weight
        u, spectrum, vh = torch.linalg.svd(phi, full_matrices=False, driver='gesvd' if phi.is_cuda else None)
        v = vh[:rank].mT
        candidate = q.to(v) @ v
        normal, rr = torch.linalg.qr(candidate - v @ (v.mT @ candidate))
        normal = normal * torch.diagonal(rr).sign()[None, :]
        angle = config['dln_rotation_angle']
        q = (torch.eye(784, device=device) + (np.cos(angle) - 1) * (v @ v.mT + normal @ normal.mT)
             + np.sin(angle) * (normal @ v.mT - v @ normal.mT))
        if selected_control:
            # Rotate two existing principal input directions to seed a negative
            # mode. Independently scale their singular values; output space and
            # task rank stay fixed. This is a task change, not a layer LR change.
            partner = config.get('dln_principal_partner', 1)
            assert 0 < partner < rank and selected_scale > 0
            indices = torch.tensor([0, partner], device=device)
            rotation = torch.eye(rank, device=device, dtype=phi.dtype)
            rotation[indices[:, None], indices[None, :]] = phi.new_tensor([
                [np.cos(principal_angle), -np.sin(principal_angle)],
                [np.sin(principal_angle), np.cos(principal_angle)]])
            right = (np.cos(angle)*v + np.sin(angle)*normal) @ rotation
            spectrum = spectrum[:rank].clone()
            spectrum[indices] *= selected_scale
            # Channel indices refer to the ORIGINAL MNIST spectrum, before any
            # rescaling changes the descending order. Singular directions stay fixed.
            for channel, multiplier in channel_scales.items():
                spectrum[channel] *= multiplier
            extended_target = ((u[:, :rank]*spectrum) @ right.mT).to(whitener.weight)
            q = (q @ (torch.eye(784, device=device, dtype=phi.dtype) + v@(rotation-torch.eye(rank, device=device, dtype=phi.dtype))@v.mT)).to(whitener.weight)
    loaders = []
    for task in range(2):
        args = classFromArgs(TaskConfig, config['tasks']['mnist'], name='mnist')
        args.single_num_classes = 10
        args.random_rotate, args.random_rotate_patch_size = bool(task), 28
        loader = TaskDataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
                                task_config=args, device=device, whitener=whitener,
                                generator=torch.Generator().manual_seed(config['seed']))
        loader.random_rotator._orthogonal_cache = {(784,): q}
        if task and extended_target is not None:
            loader.target_override = extended_target
        if task and config.get('dln_nn_rank', 0):
            # Reshape the primary spectrum BEFORE adding NN, so the original
            # rank-r spectrum transform cannot silently truncate the added modes.
            primary_rank = rank + int(config['dln_task'] == 'spectral_extension')
            loader.set_target_spectrum(config['dln_spectrum_scale'], config['dln_spectrum_power'], primary_rank)
            primary = loader.get_effective_Phi().clone()
            loader.target_override, nn = add_nonprincipal_target(
                whitener.weight, primary, rank, primary_rank, config['dln_nn_rank'],
                config['dln_nn_scale'], config['dln_new_seed']+2)
            loader.target_components = {'primary':primary, 'NN':nn}
        loaders.append(loader)
    # Validation here is train-domain regression diagnostics, not held-out accuracy.
    return PreparedLoaders(loaders, 'train'), PreparedLoaders(loaders, 'train'), PreparedLoaders(loaders, 'test')
