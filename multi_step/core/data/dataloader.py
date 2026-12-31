from torchvision import transforms
# from .augments import *
import os
import numpy as np
from .dataset import ContinualDatasets, TaskConfig, classFromArgs, MultiContinualDatasets, RandomRotator
from copy import copy

# # MEAN = [120.39586422 / 255.0, 115.59361427 / 255.0, 104.54012653 / 255.0]
# # STD = [70.68188272 / 255.0, 68.27635443 / 255.0, 72.54505529 / 255.0]
# MEAN = [0.5071,  0.4866,  0.4409]
# STD = [0.2009,  0.1984,  0.2023]
# # WA
# # MEAN = [0.5071, 0.4867, 0.4408]
# # STD = [0.2675, 0.2565, 0.2761]
from .data import transform_classes



def get_augment(config, mode='train', dataset=None):
    d = {'dataset': 'cifar', 
         'backbone': 'resnet',
         'mode': mode}
    
    if dataset is not None:
        d['dataset'] = dataset
    elif 'dataset' in config.keys():
        d['dataset'] = config['dataset']
    if 'vit_small' in config['backbone']['name'].lower():
        d['backbone'] = 'vit_small'
    elif 'vit' in config['backbone']['name'].lower():
        d['backbone'] = 'vit'
    if 'mlp' in config['backbone']['name'].lower():
        d['backbone'] = 'mlp'

    if 'mixer' in config['backbone']['name'].lower():
        d['backbone'] = 'mixer'
        
    return transform_classes[d['dataset']].get_transform(d['backbone'], d['mode'], size=config['backbone']['kwargs']['image_size'])
    

def get_dataloader(config, mode, cls_map=None, random_rotators: list[RandomRotator]=None):
    '''
    Initialize the dataloaders for Continual Learning.

    Args:
        config (dict): Parsed config dict.
        mode (string): 'trian' or 'test'.
        cls_map (dict): record the map between class and labels.
    
    Returns:
        Dataloaders (list): a list of dataloaders
    '''

    if 'tasks' in config:
        return get_cross_dataset_loader(config, mode, cls_maps=cls_map, random_rotators=random_rotators)
    else:
        assert False
        return get_single_dataset_loader(config, mode, cls_map=cls_map, random_rotators=random_rotators)

def get_cross_dataset_loader(config, mode, cls_maps:dict[str]=None, random_rotators: list[RandomRotator]=None):
    assert 'tasks' in config
    task_configs = {}
    cls_maps = copy(cls_maps) if cls_maps is not None else {}
    task_num = 0
    random_rotate_args = {k.replace('inc_', ''): v for k, v in config.items() if 'inc_random_rotate' in k or k == 'debug'}
    phi_scaling_args = {k.replace('inc_', ''): v for k, v in config.items() if 'inc_phi_scaling' in k or k == 'debug'}
    for k, v in config['tasks'].items():
        k: str
        v: dict[str]
        task_config = classFromArgs(TaskConfig, v, base_dict=random_rotate_args, name=k, **phi_scaling_args)
        if k not in cls_maps:
            if task_config.get_predefined_class_map() is not None:
                cls_map = task_config.get_predefined_class_map()
            else:
                try:
                    cls_list = os.listdir(os.path.join(task_config.data_root, mode))
                    perm = np.random.permutation(len(cls_list))
                    cls_map = dict()
                    for label, ori_label in enumerate(perm):
                        cls_map[label] = cls_list[ori_label]
                    if any(isinstance(v, str) for v in cls_map.values()):
                        cls_map = np.random.permutation(task_config.num_classes)
                except FileNotFoundError:
                    cls_map = np.random.permutation(task_config.num_classes)
            cls_maps[k] = cls_map
        cls_map = cls_maps[k]
        task_config.transform = get_augment(config, mode, dataset=k)
        task_config.cls_map = cls_map
        task_configs[k] = task_config
        task_num += task_config.task_num
    
    if mode == 'train':
        main = MultiContinualDatasets('train', task_configs)
        if random_rotators is None:
            random_rotators =  main.get_random_rotators()
        return cls_maps, random_rotators, task_num, main,  MultiContinualDatasets('train', task_configs, for_hessian=True, random_rotators=random_rotators)
    else:
        main = MultiContinualDatasets('test', task_configs, random_rotators=random_rotators)
        if random_rotate_args is None:
            random_rotate_args = main.get_random_rotators()
        return cls_maps, random_rotators, task_num, main 

def get_single_dataset_loader(config, mode, cls_map=None):
    task_num = config['task_num']
    init_cls_num = config['init_cls_num']
    inc_cls_num = config['inc_cls_num']

    data_root = config['data_root']

    trfms = get_augment(config, mode)
    # trfms = get_augment_method(config, mode)
    # trfms_list.append(transforms.ToTensor())
    # trfms_list.append(transforms.Normalize(mean=MEAN, std=STD))
    # trfms = transforms.Compose(trfms_list)

    if cls_map is None:
        assert False
        try:
            cls_list = os.listdir(os.path.join(data_root, mode))
            perm = np.random.permutation(len(cls_list))
            cls_map = dict()
            for label, ori_label in enumerate(perm):
                cls_map[label] = cls_list[ori_label]
        except FileNotFoundError:
            cls_map = np.random.permutation(config['num_classes'])

    if mode == 'train':
        return cls_map, task_num, ContinualDatasets(mode, task_num, init_cls_num, inc_cls_num, data_root, cls_map, trfms, config['batch_size']),  ContinualDatasets(mode, task_num, init_cls_num, inc_cls_num, data_root, cls_map, trfms, config['batch_size'] * 32)
    else:
        return cls_map, task_num, ContinualDatasets(mode, task_num, init_cls_num, inc_cls_num, data_root, cls_map, trfms, config['batch_size'])




    
    