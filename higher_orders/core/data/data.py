import torch
from torch import nn, Tensor
import numpy as np
from torchvision import transforms
from .nlp_tasks import LlamaEmbeddingTransform
from functools import partial
from typing import Union




class Transform:
    # PREDEFINED_CLASS_MAPS: list[list[int]] = []
    @classmethod
    def get_predefined_class_map(cls, index:int=0):
        if hasattr(cls, 'PREDEFINED_CLASS_MAPS') and len(cls.PREDEFINED_CLASS_MAPS) > 0 and index >= 0:
            return cls.PREDEFINED_CLASS_MAPS[index]
        return None
    @classmethod
    def get_transform(cls, model_type, mode, size=None):
        if model_type == 'resnet':
            if mode == 'train':
                return cls.resnet_train_transform
            elif mode == 'test':
                return cls.resnet_test_transform
        elif model_type == 'vit':
            if mode == 'train':
                return cls.vit_train_transform
            elif mode == 'test':
                return cls.vit_test_transform
        elif model_type == 'vit_small':
            if mode == 'train':
                return cls.vit_small_train_transform
            elif mode == 'test':
                return cls.vit_small_test_transform
        elif model_type == 'mlp':
            if mode == 'train':
                return cls.mlp_train_transform
            elif mode == 'test':
                return cls.mlp_test_transform
        elif model_type == 'mixer':
            if size is not None and size == 224:
                if mode == 'train':
                    return cls.mixer_train_transform224
                elif mode == 'test':
                    return cls.mixer_test_transform224
            else:
                if mode == 'train':
                    return cls.mixer_train_transform
                elif mode == 'test':
                    return cls.mixer_test_transform
        else:
            raise ValueError("Unsupported model type")


class CIFARTransform(Transform):
    MEAN = [0.5071,  0.4866,  0.4409]
    STD = [0.2675, 0.2565, 0.2761]
    
    common_trfs = [transforms.ToTensor(),
                   transforms.Normalize(mean=MEAN, std=STD)]
    
    resnet_train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        *common_trfs
    ])
    
    resnet_test_transform = transforms.Compose([*common_trfs])

    mixer_train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.Resize(224),
        *common_trfs
    ])
    
    mixer_test_transform = transforms.Compose([
        transforms.Resize(224),
        *common_trfs
    ])

    mixer_train_transform224 = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.Resize(224),
        *common_trfs
    ])
    
    mixer_test_transform224 = transforms.Compose([
        transforms.Resize(224),
        *common_trfs
    ])
    
    # from 
    dset_mean = (0., 0., 0.)
    dset_std = (1., 1., 1.)
    vit_train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])
    
    vit_test_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])

    vit_small_train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])
     
    vit_small_test_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])

    mlp_test_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])

    mlp_train_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])
    
    
    
class ImageNetTransform(Transform):
    MEAN=[0.4914, 0.4822, 0.4465]
    STD=[0.2023, 0.1994, 0.2010]
    
    common_trfs = [transforms.ToTensor(),
                   transforms.Normalize(mean=MEAN, std=STD)]
    
    resnet_train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        *common_trfs
    ])
    
    resnet_test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        *common_trfs
    ])
    
    
    dset_mean = (0., 0., 0.)
    dset_std = (1., 1., 1.)
    vit_train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])
    
    vit_test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(dset_mean, dset_std),
    ])
    
    

def _chanelize(x: torch.Tensor):
    if len(x.shape) < 3:
        x = x.unsqueeze(dim=0)
    else:
        assert x.shape[0] == 1, x.shape
    return x
class MNISTTransform(Transform):
    PREDEFINED_CLASS_MAPS = [[1,2,4,7,9,0, 3, 5, 6, 8]]
    MEAN = (0.1307,)
    STD = (0.3081,)

    mlp_train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    mlp_test_transform = mlp_train_transform


    mixer_train_transform = transforms.Compose([
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        _chanelize,
    ])
    mixer_test_transform = mixer_train_transform

    mixer_train_transform224 = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        _chanelize,
    ])

    mixer_test_transform224 = mixer_train_transform224

    @classmethod
    def get_transform(cls, model_type, mode, size=None):
        if size != 224 and size != 28:
            cls.mixer_train_transform.transforms[0] = transforms.Resize(size)
        return super().get_transform(model_type, mode, size)

class SST2Transform(Transform):
    transform_object: LlamaEmbeddingTransform = None

    @classmethod
    def _load_object(cls):
        if cls.transform_object is None:
            cls.transform_object = LlamaEmbeddingTransform()

    @classmethod
    def vit_small_train_transform(cls, x):
        cls._load_object()
        return cls.transform_object(x)
    @classmethod
    def vit_small_test_transform(cls, x):
        return cls.vit_small_train_transform(x)
    @classmethod
    def resnet_train_transform(cls, x):
        return cls.vit_small_train_transform(x)
    @classmethod
    def resnet_test_transform(cls, x):
        return cls.vit_small_train_transform(x)
    @classmethod
    def mixer_train_transform(cls, x):
        return cls.vit_small_train_transform(x)
    @classmethod
    def mixer_test_transform(cls, x):
        return cls.vit_small_train_transform(x)
    @classmethod
    def mixer_train_transform224(cls, x):
        return cls.vit_small_train_transform(x)
    @classmethod
    def mixer_test_transform224(cls, x):
        return cls.vit_small_train_transform(x)

class DiagonalTransform(Transform):
    @classmethod
    def mixer_train_transform(cls, x):
        return x
    @classmethod
    def mixer_test_transform(cls, x):
        return x
    

    
transform_classes = {
    'cifar': CIFARTransform,
    'cifar10': CIFARTransform,
    'cifar100': CIFARTransform,
    'imagenet': ImageNetTransform,
    'mnist': MNISTTransform,
    'sst2': SST2Transform,
    'diagonal': DiagonalTransform,
}