import os
import uuid
import scipy.linalg
import torch
from torch import nn
from time import time
import torch.utils
from tqdm import tqdm
from core.data import get_dataloader
from core.utils import init_seed, AverageMeter, get_instance, GradualWarmupScheduler, count_parameters, OptimizerWithUpdate
import core.model as arch
from core.model.buffer import *
from core.model import bic, Finetune
from torch.utils.data import DataLoader
import numpy as np
import sys
from core.utils import Logger, fmt_date_str
from torch.optim.lr_scheduler import MultiStepLR
import torch.optim as optim
from copy import deepcopy
from pprint import pprint
from core.hessian import HigherOrderStatistics, TheoreticalForgetting, hessian_spectrum, GradientBackup, orthogonal_initialization, RequiresGradBackup
from core.hessian import get_esd_plot, get_cdf_plot, cdf_generate, effective_rank_scatter, effective_rank_scatter_of_prefix_product, effective_rank_scatter_of_power, contribution_of_top_singular_values, singular_values
from core.utils import decorators, AvoidDeepCopy
from core.utils.training_budget import task_epoch_budget, apply_old_weight_decay_schedule
from math import log10
from core.model.backbone.skip_connections import BinomialArgs, BinomialStatisticsController, DepthContributionArgs

import gc
# def reloading(x): return x

from core.scheduler import CosineSchedule

import comet_ml


class Trainer(object):
    """
    The Trainer.

    Build a trainer from config dict, set up optimizer, model, etc.
    """

    def __init__(self, rank, config):
        self.rank = rank
        self.config = config
        self.config['rank'] = rank
        self.distribute = self.config['n_gpu'] > 1  # 暂时不考虑分布式训练


        self.logger, self.exp = self._init_logger(config)
        self.device = self._init_device(config)

        self.config['backbone']['kwargs']['binomial_args'] = BinomialArgs(False, AvoidDeepCopy(self.exp), histogram_threshold=self.config.get('binomial_histogram_threshold', 1e-6), will_be_activated=self.config['binomial_per_epoch'] > 0)

        pprint(self.config)

        # self.init_cls_num, self.inc_cls_num, self.task_num = self._init_data(config)
        self.model = self._init_model(config)
        if hasattr(self.model, 'set_experiment'):
            self.model.set_experiment(AvoidDeepCopy(self.exp))
        (
            self.train_loader,
            self.test_train_loader,
            self.test_loader,
        ) = self._init_dataloader(config)

        if 'depth' in self.config['backbone']['kwargs']:
            if hasattr(self.model.backbone, 'physical_depth'):
                self.config['depth_for_visualization'] = max(self.model.backbone.physical_depth(self.config['backbone']['kwargs']['depth']), 0.1)
            else:
                self.config['depth_for_visualization'] = max(self.config['backbone']['kwargs']['depth'], 0.1)
            self.exp.log_parameter('depth_for_visualization', self.config['depth_for_visualization'])

        self.buffer = self._init_buffer(config)

        self.task_idx = 0
        (
            self.init_epoch,
            self.inc_epoch,
            self.optimizer,
            self.scheduler,
            self.warmup,
        ) = self._init_optim(config)

        self.train_meter, self.test_meter = self._init_meter()

        self.val_per_epoch = config['val_per_epoch']



        if self.config["classifier"]["name"] == "bic":
            self.stage2_epoch = config['stage2_epoch']

        self.global_step = 0
        self.task_step = 0

        self.hos = HigherOrderStatistics(None, self.model, self.optimizer, self.exp)
        self.theoretical_forgetting = {
            'random': TheoreticalForgetting('random'),
            'frozen_approx': TheoreticalForgetting('frozen_approximated'),
            'approximated': TheoreticalForgetting('approximated'),
            'static': TheoreticalForgetting('static'),
        }
        self.epoch_idx = 0

        self.frozen_hos: list[HigherOrderStatistics] = []
        self.dln_experiment = None

    @property
    def binomial_args(self) -> BinomialArgs:
        return self.config['backbone']['kwargs']['binomial_args']


    def _init_logger(self, config, mode='train'):
        '''
        Init logger.

        Args:
            config (dict): Parsed config file.

        Returns:
            logger (Logger)
        '''

        save_path = config['save_path']
        log_path = os.path.join(save_path, "log")
        if not os.path.isdir(log_path):
            os.mkdir(log_path)
        log_prefix = config['classifier']['name'] + "-" + config['backbone']['name'] + "-" + f"epoch{config['epoch']}" #mode
        log_file = os.path.join(log_path, "{}-{}.log".format(log_prefix, fmt_date_str()))

        logger = Logger(log_file)

        # hack sys.stdout
        sys.stdout = logger

        # Optional local logging keeps the original exp interface and avoids network access.
        if config.get('local_log_dir'):
            from core.utils.local_experiment import LocalExperiment
            exp = LocalExperiment(config['local_log_dir'])
        else:
            exp = comet_ml.Experiment(
                workspace=config['workspace_name'], project_name=config['project_name'])
        exp.set_name(config['experiment_name'] + '_' + str(uuid.uuid4().hex))
        exp.log_parameters(config)

        return logger, exp

    def _init_device(self, config):
        """"
        Init the devices from the config.

        Args:
            config(dict): Parsed config file.

        Returns:
            device: a device.
        """
        init_seed(config['seed'], config['deterministic'])
        device = torch.device("cuda:{}".format(config['device_ids']))

        return device


    def _init_files(self, config):
        pass

    def _init_writer(self, config):
        pass

    def _init_meter(self, ):
        """
        Init the AverageMeter of train/val/test stage to cal avg... of batch_time, data_time,calc_time ,loss and acc1.

        Returns:
            tuple: A tuple of train_meter, val_meter, test_meter.
        """
        train_meter = AverageMeter(
            "train",
            ["batch_time", "data_time", "calc_time", "loss", "acc1"],
        )

        test_meter = AverageMeter(
            "test",
            ["batch_time", "data_time", "calc_time", "loss", "acc1"],
        )

        return train_meter, test_meter

    def _init_optim(self, config, stage2=False, n_epoch=None):
        """
        Init the optimizers and scheduler from config, if necessary, load the state dict from a checkpoint.

        Args:
            config (dict): Parsed config file.

        Returns:
            tuple: A tuple of optimizer, scheduler.
        """
        torch.optim.SGD
        if stage2:
            optimizer = get_instance(
                torch.optim, "optimizer", config, task_idx=self.task_idx, params=self.model.get_parameters(config)
            )
        else:
            optimizer = get_instance(
                torch.optim, "optimizer", config, task_idx=self.task_idx, params=self.model.get_parameters(config)
            )
        optimizer = OptimizerWithUpdate(optimizer)
        print(optimizer.optimizer)




        if 'init_epoch' in config.keys():
            init_epoch = config['init_epoch']
        else:
            init_epoch = config['epoch']

        # Check if the learning rate scheduler specified in the configuration is "CosineSchedule"
        if config['lr_scheduler']['name'] == "CosineSchedule":
            self.warmup_steps = 50
            scheduler = CosineSchedule(optimizer,
                K=config['lr_scheduler']['kwargs'].get('K',
                    max(n_epoch if n_epoch is not None else init_epoch, 5)
                )
            )
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/self.warmup_steps,end_factor=1.0, total_iters=self.warmup_steps-1, last_epoch=-1, verbose=True)
        else:
            scheduler = get_instance(
                torch.optim.lr_scheduler, "lr_scheduler", config, optimizer=optimizer)
            self.warmup_steps = config['warmup']
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1/self.warmup_steps,end_factor=1.0, total_iters=self.warmup_steps-1, last_epoch=-1)

        return init_epoch, config['epoch'], optimizer, scheduler, warmup_scheduler

    # def _init_data(self, config):
        # return config['init_cls_num'], config['inc_cls_num'], config['task_num']

    def _init_model(self, config):
        """
        Init model(backbone+classifier) from the config dict and load the pretrained params or resume from a
        checkpoint, then parallel if necessary .

        Args:
            config (dict): Parsed config file.

        Returns:
            tuple: A tuple of the model and model's type.
        """
        backbone = get_instance(arch, "backbone", config, skip_connection_args=DepthContributionArgs(self.config['rezero_initialization'], self.config['input_embedding_initialization_scaling']))

        dic = {"backbone": backbone, "device": self.device, "experiment": AvoidDeepCopy(self.exp)}
        model: nn.Module = get_instance(arch, "classifier", config, **{**dic, 'binomial_args': self.binomial_args})

        model = model.to(self.device)
        if hasattr(model.backbone, 'exp') and model.backbone.exp is None:
            model.backbone.exp = AvoidDeepCopy(self.exp)
        if config.get('orthogonal_initialization', False):
            depth = 0
            for m in model.modules():
                if isinstance(m, nn.Linear):
                    depth += 1

            orthogonal_initialization(model, epsilon=config['classifier']['kwargs']['loss_args']['target_scaling'] ** (1.2/depth))

        if 'xavier_initialization' in config and config['xavier_initialization']:
            with torch.no_grad():
                for name, m in model.named_modules():
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_normal_(m.weight)


        if 'initialization_scaling' in config:
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(config['initialization_scaling'])

        print(backbone)
        print("Trainable params in the model: {}".format(count_parameters(model)))
        return model

    def _init_dataloader(self, config):
        '''
        Init DataLoader

        Args:
            config (dict): Parsed config file.

        Returns:
            train_loaders (list): Each task's train dataloader.
            test_loaders (list): Each task's test dataloader.
        '''
        if config.get('dln_data_cache'):
            from core.data.prepared_mnist import prepared_mnist_loaders
            self.task_num = 2
            return prepared_mnist_loaders(config, self.device)

        cls_map, random_rotators, self.task_num, train_loaders, test_train_loaders = get_dataloader(config, "train")
        _, _, _, test_loaders = get_dataloader(config, "test", cls_map=cls_map, random_rotators=random_rotators)

        train_loaders.device = self.device
        test_train_loaders.device = self.device
        test_loaders.device = self.device

        return train_loaders, test_train_loaders, test_loaders

    def _init_buffer(self, config):
        '''
        Init Buffer

        Args:
            config (dict): Parsed config file.

        Returns:
            buffer (Buffer): a buffer for old samples.
        '''
        buffer = get_instance(arch, "buffer", config)

        return buffer

    def get_training_batch(self, dataloader):
        device = next(self.model.parameters()).device
        if hasattr(dataloader, 'device'):
            dataloader.device = device
        batch = next(iter(dataloader))
        X, Y = batch['image'], batch['regression'] if 'regression' in batch else batch['label']
        X = X.to(device)
        Y = Y.to(device)
        return X, Y

    def get_training_data(self, dataloader):
        device = next(self.model.parameters()).device
        if hasattr(dataloader, 'device'):
            dataloader.device = device
        batch = next(iter(dataloader))
        return {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
        }

    #@reloading
    def before_task(self, n_epoch):
        self.model.train()
        # Prepared two-component targets already transform their primary spectrum
        # before adding NN. Applying the rank-r transform again would delete NN.
        if self.task_idx > 0 and not self.config.get('dln_nn_rank', 0) and (self.config.get('dln_spectrum_scale', 1.) != 1. or self.config.get('dln_spectrum_power', 1.) != 1.):
            seen = set()
            for bank in (self.train_loader, self.test_train_loader, self.test_loader):
                loader = bank.get_loader(self.task_idx, 'train')
                if id(loader) not in seen:
                    rank = self.config['tasks']['mnist']['rank'] + int(self.config.get('dln_task') == 'spectral_extension')
                    loader.set_target_spectrum(self.config['dln_spectrum_scale'], self.config['dln_spectrum_power'], rank)
                    seen.add(id(loader))
        if hasattr(self.model, 'before_task'):
            self.model.before_task(self.task_idx, self.buffer, self.train_loader.get_loader(self.task_idx), self.test_loader.get_loader(self.task_idx))
        if self.task_idx == 0 and self.config.get('dln_output') and self.config.get('xavier_initialization'):
            # The first classifier is created here, after _init_model's Xavier
            # pass. Apply the requested initialization to this DLN layer too.
            torch.nn.init.xavier_normal_(self.model.get_weights(0)[-1])
        if self.task_idx == 0 and self.config.get('dln_old_checkpoint'):
            checkpoint = torch.load(self.config['dln_old_checkpoint'], map_location=self.device, weights_only=False)
            weights = self.model.get_weights(0)
            assert len(weights) == len(checkpoint['weights'])
            assert torch.allclose(checkpoint['phi'].to(self.device), self.train_loader.get_loader(0).get_Phi(), rtol=1e-6, atol=1e-6)
            with torch.no_grad():
                for weight, saved in zip(weights, checkpoint['weights']):
                    assert weight.shape == saved.shape
                    weight.copy_(saved)

        # for name, p in self.model.named_parameters():
            # print(f"{name}.requires_grad={p.requires_grad}")
        dataloader = self.test_train_loader.get_loader(self.task_idx, 'train')
        Phi = dataloader.get_Phi()
        if Phi is not None:
            svdvals = torch.linalg.svdvals(Phi)
            print("Singular values of Phi: [", svdvals[9].item(), ",", svdvals[0].item(), ']')
        self.task_step = 0

        (
            _, __,
            self.optimizer,
            self.scheduler,
            self.warmup,
        ) = self._init_optim(self.config, n_epoch=n_epoch)
        self.hos.optim = self.optimizer

        if self.task_idx > 0:
            if self.config.get('dln_output') and self.warmup is not None:
                # LinearLR changes lr in its constructor. Disabling only its steps
                # otherwise silently leaves new-task SGD at inc_lr / warmup.
                for group, base_lr in zip(self.optimizer.param_groups, self.warmup.base_lrs):
                    group['lr'] = base_lr
            self.warmup = None
            if getattr(self.model, 'stable_quadratic', False):
                groups = self.optimizer.param_groups
                assert all(group.get('momentum', 0.) == 0 and group.get('weight_decay', 0.) == 0 for group in groups)
                assert all(float(group['lr']) == float(groups[0]['lr']) for group in groups)
                self.model.quadratic_step_lr = float(groups[0]['lr'])
            if self.config.get('dln_output'):
                from core.dln_experiment import DLNExperiment
                # Shared optional recording points capture the exact intervention
                # boundary for both GD and delayed PrincipalOnly prefix audits.
                diagnostic_steps = [int(v) for v in self.config.get('dln_diagnostic_steps', '').split(',') if v.strip()]
                self.dln_experiment = DLNExperiment(self.config['dln_output'], self.config['inc_step'], diagnostic_steps=diagnostic_steps, dense_steps=self.config.get('dln_dense_steps', 200))
                self.dln_experiment.start(self.model, self.train_loader.get_loader(0), self.train_loader.get_loader(self.task_idx))


    def _log_effective_rank(self):
        x_effective_rank, y_effective_rank = effective_rank_scatter(self.model)
        self.exp.log_curve(
            name="Effective Rank",
            x= x_effective_rank, y=y_effective_rank,
            step=self.global_step
        )
        x_effective_rank_pp, y_effective_rank_pp = effective_rank_scatter_of_prefix_product(self.model)
        self.exp.log_curve(
            name="Effective Rank of Prefix Products",
            x= x_effective_rank_pp, y=y_effective_rank_pp,
            step=self.global_step
        )

        for p in [2, 3]:
            x, y = effective_rank_scatter_of_power(self.model, p)
            self.exp.log_curve(
                name=f"Effective Rank of Weight {p} Power",
                x= x, y=y,
                step=self.global_step
            )
        svdvals = singular_values(self.model)
        topns = [5,10,15]
        for top, x, y in zip(*contribution_of_top_singular_values(self.model, topns, svdvals)):
            self.exp.log_curve(
                name=f"Contribution of Top {top} Singular Values",
                x=x, y=y,
                step=self.global_step
            )

        top5_singular_values = torch.stack([v[:5] for v in svdvals]).transpose(0, 1)
        for i, v in enumerate(top5_singular_values):
            self.exp.log_curve(
                name=f"Weight {i+1}-th Singular Value",
                x=list(range(len(v))), y=[float(vv) for vv in v],
                step=self.global_step
            )








    def _log_gradient_norm(self):
        self.model.train()
        self.model.zero_grad()
        count = 0
        with torch.set_grad_enabled(True):
            for batch_idx, batch in enumerate(self.train_loader.get_loader(self.task_idx)):
                if batch_idx >= self.step_per_epoch:
                    break
                self._batch_propagate(batch_idx, batch)
                count += 1
        with torch.no_grad():
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad /= count


        weight_decay = self.optimizer.optimizer.param_groups[0]['weight_decay']
        n_linears = 0
        grad_norm = []
        weight_norm = []
        inner_product = []
        product_difference = []
        weight_product_difference = []
        prefix_product_norms = []
        last_product = None
        last_weight = None
        prefix_product = None
        with torch.no_grad():
            for name, m in self.model.named_modules():
                if isinstance(m, nn.Linear) and m.weight.grad is not None:
                    n_linears += 1
                    w = m.weight
                    w.grad = w.grad + weight_decay * w.data

                    grad_norm.append(w.grad.norm().item())
                    weight_norm.append(w.norm().item())
                    product = torch.matmul(w.T, w.grad)
                    inner_product.append(product.norm().item())

                    if prefix_product is None:
                        prefix_product = w
                    else:
                        prefix_product = w @ prefix_product
                    prefix_product_norms.append(prefix_product.norm().item())

                    if last_product is not None:
                        product_difference.append((product - last_product).norm().item())
                    if last_weight is not None:
                        new_product = torch.matmul(w.T, w)
                        old_product = torch.matmul(last_weight, last_weight.T)
                        scaled_old_product = torch.trace(new_product) / torch.trace(old_product) * old_product
                        weight_product_difference.append((new_product - scaled_old_product).norm().item())
                    last_weight = w.data
                    last_product = torch.matmul(w.grad, w.T)


        linear_layer_idx = list(range(n_linears))
        self.exp.log_curve(
            name="Gradient Norm in Linear Layers",
            x=linear_layer_idx, y=grad_norm,
            step=self.global_step
        )
        self.exp.log_curve(
            name='Weight Norm in Linear Layers',
            x=linear_layer_idx, y=weight_norm,
            step=self.global_step
        )
        self.exp.log_curve(
            name='Weight Norm of Prefix Products',
            x=linear_layer_idx, y=prefix_product_norms,
            step=self.global_step
        )
        self.exp.log_curve(
            name='Grad-Norm Product Norm in Linear Layers',
            x=linear_layer_idx, y=inner_product,
            step=self.global_step
        )
        self.exp.log_curve(
            name='Grad-Norm Product Difference',
            x=linear_layer_idx[1:], y=product_difference,
            step=self.global_step
        )
        self.exp.log_curve(
            name='Weight Product Difference',
            x=linear_layer_idx[1:], y=weight_product_difference,
            step=self.global_step
        )

        self.model.zero_grad()

    def _freeze_patch_mixer(self, model):
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv1d):
                m.requires_grad_(False)
                print(f"freezing {name} with kernel_size={m.kernel_size}")
            if isinstance(m, nn.LayerNorm):
                m.requires_grad_(False)
                print(f"freezing {name}")

    #@reloading
    def after_task(self):
        self.optimizer.zero_update()
        frozen_model = self.model.clone()
        frozen_model.eval()
        # self._freeze_patch_mixer(frozen_model)
        self.frozen_hos.append(HigherOrderStatistics(self.task_idx, frozen_model, self.optimizer, self.exp))
        for p in self.frozen_hos[-1].model.parameters():
            p.update = None

        if hasattr(self.model, 'after_task'):
            self.model.after_task(self.task_idx, self.buffer, self.train_loader.get_loader(self.task_idx), self.test_loader.get_loader(self.task_idx))

        validate_dict = self._validate(self.task_idx, self.test_train_loader)
        for tf in self.theoretical_forgetting.values():
            tf.after_task(validate_dict['per_task_loss'][-1])
        self.exp.log_metrics(
            {
                **{v.name + '_forget': v.losses[-1] for k, v in self.theoretical_forgetting.items()},
                **{'actual_forgetting_loss': validate_dict['per_task_loss'][-1]}
            },
            prefix=f'task_{self.task_idx}',
            step=self.global_step
        )


        self.model.eval()
        if not self.config.get('fast', False):
            gc.collect()
            torch.cuda.empty_cache()
            eigenvalues, weights = hessian_spectrum(self.model, *self.get_training_batch(self.test_train_loader.get_loader(self.task_idx, mode='train')), task_idx=self.task_idx, n_v=3)
            if self.config['dump_path'] is not None:
                prefix = os.path.join(self.config['dump_path'], f'HessianSpectrum_task{self.task_idx}_{self.task_step}')
                torch.save(weights, prefix + '_weights.pth')
                torch.save(eigenvalues, prefix + '_eigenvalues.pth')
            self.exp.log_image(
                name=f"Hessian Spectrum Density at the End of Task {self.task_idx}",
                image_data=get_esd_plot(eigenvalues, weights),
                image_channels='first'
            )
            self.exp.log_image(
                name=f"Hessian Spectrum CDF at the End of Task {self.task_idx}",
                image_data=get_cdf_plot(eigenvalues, weights),
                image_channels='first'
            )
            y, x = cdf_generate(eigenvalues, weights)
            self.exp.log_curve(
                name=f"Hessian Spectrum CDF at the End of Task {self.task_idx} (vector)",
                x=x, y=y,
                step=self.global_step
            )
            # self.exp.log_image(
                # name=f"Net Hessian Spectrum CDF at the End of Task {self.task_idx}",
                # image_data=get_cdf_plot(eigenvalues, weights, weighted_by_self=True, dump_path=os.path.join(self.config['dump_path'], f'HessianSpectrum_task{self.task_id}_{self.task_step}')),
                # image_channels='first'
            # )
            y, x = cdf_generate(eigenvalues, weights, weighted_by_self=True)
            self.exp.log_curve(
                name=f"Net Hessian Spectrum CDF at the End of Task {self.task_idx} (vector)",
                x=x, y=y,
                step=self.global_step
            )

            try:
                self._log_effective_rank()
            except:
                pass
            self._log_gradient_norm()

            # self._freeze_patch_mixer(self.model)

    @torch.no_grad()
    def _log_initialization(self):
        linears = [m for m in self.model.modules() if isinstance(m, nn.Linear)]
        imbalance_norms = []
        imbalance_singular_values = []
        for i, l in enumerate(linears[:-1]):
            current_weight = l.weight
            next_weight = linears[i+1].weight

            imbalance = current_weight @ current_weight.T - next_weight.T @ next_weight

            imbalance_norms.append(imbalance.norm())
            imbalance_singular_values.append(torch.linalg.svdvals(imbalance)[:5])

        self.exp.log_curve(
            'Initialization Imbalance Norm',
            x=list(range(len(imbalance_norms))), y=[float(v) for v in imbalance_norms],
            step=1
        )
        if len(imbalance_singular_values) > 0:
            imbalance_singular_values = torch.stack(imbalance_singular_values).transpose(0, 1)
            for i, svdvals in enumerate(imbalance_singular_values):
                self.exp.log_curve(
                    name=f'Initialization Imbalance {i+1}-th Singular Value',
                    x=list(range(len(svdvals))), y = [float(s) for s in svdvals],
                    step=1
                )







    #@reloading
    def train_loop(self,):
        """
        The norm train loop:  before_task, train, test, after_task
        """
        self._log_initialization()
        experiment_begin = time()
        if self.config['save']:
            saves = {
                'initialization_model': {k: v.detach().clone() for k, v in self.model.state_dict().items()},
                'Phi': self.train_loader.get_loader(0).get_Phi(),
            }
        for task_idx in range(self.task_num):
            self.task_idx = task_idx
            print("================Task {} Start!================".format(task_idx))
            dataloader = self.train_loader.get_loader(task_idx)
            self.buffer.total_classes += dataloader.task_config.single_num_classes
            n_epoch = self.init_epoch if task_idx == 0 else self.inc_epoch
            if task_idx == 0 and self.config.get('dln_old_checkpoint'):
                n_epoch = 0
            n_epoch = task_epoch_budget(task_idx, n_epoch, len(dataloader), self.config)
            self.before_task(n_epoch=n_epoch)


            # print(self.optimizer)


            if isinstance(self.buffer, (LinearBuffer, LinearHerdingBuffer)) and task_idx != 0:

                if self.config['classifier']['name'] == "bic":
                    dataloader, val_dataloader = bic.split_data(copy.deepcopy(dataloader), copy.deepcopy(self.buffer), self.config['batch_size'], task_idx)

                elif len(self.buffer.images) > 0:
                    datasets = dataloader.dataset
                    datasets.images.extend(self.buffer.images)
                    datasets.labels.extend(self.buffer.labels)
                    dataloader = DataLoader(
                        datasets,
                        shuffle = True,
                        batch_size = self.config['batch_size'],
                        drop_last = False,
                        num_workers = 8
                    )


            print("================Task {} Training!================".format(self.task_idx))
            print("The training samples number: {}".format(len(dataloader.dataset)))

            last_train_loss = None
            little_change = 0
            best_acc = 0.
            decay_history = []
            for epoch_idx in range(n_epoch):
                self.epoch_idx += 1
                apply_old_weight_decay_schedule(self.optimizer, task_idx, epoch_idx, self.config)
                decay_values = [float(group.get('weight_decay', 0.)) for group in self.optimizer.param_groups]
                decay_history.append(decay_values)
                self.exp.log_metrics({f'group_{i}': value for i, value in enumerate(decay_values)},
                                     prefix=f'task_{task_idx}_weight_decay',
                                     step=self.global_step, epoch=self.epoch_idx)

                print("learning rate: {}".format([float(group['lr']) for group in self.optimizer.param_groups]))
                print(f"================ Train on the train set from {dataloader.task_config.name} ================")
                train_meter = self._train(epoch_idx, dataloader)
                print("Epoch [{}/{}] |\tLoss: {:.6f} \tAverage Acc: {:.2f} ".format(epoch_idx, n_epoch, train_meter.avg('loss'), train_meter.avg("acc1")))
                step_budget_done = task_idx > 0 and self.task_step >= self.config.get('inc_step', float('inf'))

                if last_train_loss is not None and abs(last_train_loss - train_meter.avg('loss')) < 1e-8 and False:
                    little_change += 1
                    if little_change > 8:
                        print("The training loss is not changing, stop training.")
                        break
                else:
                    last_train_loss = train_meter.avg('loss')
                    little_change = 0

                if (epoch_idx+1) % self.val_per_epoch == 0 or (epoch_idx+1)==n_epoch or step_budget_done:
                    print(f"================ Test on the test set from {dataloader.task_config.name} ================")
                    test_acc = self._validate(task_idx)
                    best_acc = max(test_acc["avg_acc"], best_acc)
                    print(
                    " * Average Acc: {:.2f} Best acc {:.2f}".format(test_acc["avg_acc"], best_acc)
                    )
                    print(
                    " * Per-Task Acc:{}".format(test_acc['per_task_acc'])
                    )
                    self.exp.log_metrics(
                        {
                            'acc1': float(test_acc["avg_acc"]),
                            'loss': float(test_acc["avg_loss"])
                        },
                        prefix=f'task_{self.task_idx}_testing',
                        step=self.global_step,
                        epoch=self.epoch_idx
                    )
                    # self._log_effective_rank()
                    # self._log_gradient_norm()
                    if not self.config.get('no_theoretical_alignment', False):
                        self._potential_theoretical_alignment(self.scheduler.get_last_lr()[0])

                if self.config['alignment_per_epoch'] > 0 and (epoch_idx + 1) % self.config['alignment_per_epoch'] == 0:
                    self._actual_alignment(30)

                if self.config['binomial_per_epoch'] > 0 and ((epoch_idx + 1) % self.config['binomial_per_epoch'] == 0 or (epoch_idx + 1) == self.inc_epoch):
                    self.binomial_statistics(task_idx)

                self.scheduler.step()
                if step_budget_done:
                    break

            self.after_task()
            if task_idx == 0 and self.config.get('dln_save_old_checkpoint'):
                path = self.config['dln_save_old_checkpoint']
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                torch.save(dict(weights=[w.detach().cpu() for w in self.model.get_weights(0)],
                                phi=dataloader.get_Phi().detach().cpu(), old_steps=self.task_step,
                                old_epochs=n_epoch, seed=self.config['seed'],
                                weight_decay_history=decay_history), path)
            if task_idx == 0 and self.config.get('dln_stop_after_old', False):
                break

            # stage_2  train
            if self.config["classifier"]["name"] == "bic" and task_idx != 0:
                assert False
                self.model.backbone.eval()
                (_, __,
                    self.optimizer,
                    self.scheduler,
                    self.warmup,
                ) = self._init_optim(self.config, stage2=True)

                scheduler = GradualWarmupScheduler(
                    self.model.bias_optimizer, self.config
                )

                print("================ Train on the train set (stage2)================")
                for epoch_idx in range(self.stage2_epoch):
                    print("learning rate: {}".format([float(group['lr']) for group in self.optimizer.param_groups]))
                    print("================ Train on the train set ================")
                    train_meter = self.stage2_train(epoch_idx, val_dataloader)
                    print("Epoch [{}/{}] |\tLoss: {:.3f} \tAverage Acc: {:.3f} ".format(epoch_idx, self.stage2_epoch, train_meter.avg('loss'), train_meter.avg("acc1")))


                    if (epoch_idx+1) % self.val_per_epoch == 0 or (epoch_idx+1)==self.inc_epoch:
                        print("================ Test on the test set (stage2)================")
                        test_acc = self._validate(task_idx)
                        best_acc = max(test_acc["avg_acc"], best_acc)
                        print(
                        " * Average Acc: {:.3f} Best acc {:.3f}".format(test_acc["avg_acc"], best_acc)
                        )
                        print(
                        " * Per-Task Acc:{}".format(test_acc['per_task_acc'])
                        )

                    self.scheduler.step()

            if self.buffer.buffer_size > 0:
                if self.buffer.strategy == None:
                    pass
                if self.buffer.strategy == 'herding':
                    hearding_update(self.train_loader.get_loader(task_idx).dataset, self.buffer, self.model.backbone, self.device)
                elif self.buffer.strategy == 'random':
                    random_update(self.train_loader.get_loader(task_idx).dataset, self.buffer)


            print("================Task {} Testing!================".format(task_idx))
            test_acc = self._validate(task_idx)
            best_acc = max(test_acc["avg_acc"], best_acc)
            print(" * Average Acc: {:.2f} Best acc {:.2f}".format(test_acc["avg_acc"], best_acc))
            print(" * Per-Task Acc:{}".format(test_acc['per_task_acc']))

        if self.config['save']:
            saves['final_model'] = self.model.state_dict()
            torch.save(saves, os.path.join(self.config['save']))
        if self.config.get('dln_output'):
            import json
            with open(os.path.join(self.config['dln_output'], 'done.json'), 'w') as handle:
                json.dump(dict(complete=True, task=self.task_idx, steps=self.task_step,
                               old_checkpoint=self.config.get('dln_old_checkpoint'),
                               seconds=time()-experiment_begin), handle, indent=2)
            self.exp.flush()

    #@reloading
    def stage2_train(self, epoch_idx, dataloader):
        """
        The train stage.

        Args:
            epoch_idx (int): Epoch index

        Returns:
            dict:  {"avg_acc": float}
        """
        assert False
        self.model.eval()
        for _ in range(len(self.model.bias_layers)):
            self.model.bias_layers[_].train()
        meter = self.train_meter
        meter.reset()


        with tqdm(total=len(dataloader)) as pbar:
            for batch_idx, batch in enumerate(dataloader):
                output, acc, loss = self.model.bias_observe(batch)

                #self.optimizer.zero_grad()

                #loss.backward()

                #self.optimizer.step()
                pbar.update(1)

                meter.update("acc1", acc)
                meter.update("loss", loss.item())


        return meter

    @torch.no_grad()
    def _log_inverse_based_alignment(self):
        self.model.train()
        weights = [m.weight for m in self.model.modules() if isinstance(m, nn.Linear) and m.weight.requires_grad]
        if len(weights) != 2:
            return
        
        V0, U0 = weights
        updated_V0, updated_U0 = [w + w.update for w in weights]
        Phi = self.train_loader.get_loader(self.task_idx).get_Phi()
        U_Phi, s_Phi, V_Phi = Phi.svd()
        assert len(s_Phi.shape) == 1
        rank = int((s_Phi.sum().square() / s_Phi.square().sum()).ceil())
        U_Phi = U_Phi[:, :rank]
        V_Phi = V_Phi[:, :rank]
        s_Phi = s_Phi[:rank]
        U = U_Phi.T @ U0
        V = V0 @ V_Phi
        updated_U = U_Phi.T @ updated_U0
        updated_V = updated_V0 @ V_Phi

        difference = U - s_Phi.unsqueeze(dim=-1) * V.pinverse()
        view_point = U
        inverse_difference = s_Phi.unsqueeze(dim=-1) * (V.pinverse() - updated_V.pinverse())
        
        self.exp.log_metrics(
            {
                'absolute_F': float(difference.norm()),
                'relative_F': float(difference.norm() / view_point.norm()),
                'absolute_spectral': float(torch.linalg.matrix_norm(difference, ord=2)),
                'relative_spectral': float(torch.linalg.matrix_norm(difference, ord=2) / torch.linalg.matrix_norm(view_point, ord=-2)),
                "absolute_change_of_inverse_F": float(inverse_difference.norm()),
                "relative_change_of_inverse_F": float(inverse_difference.norm() / view_point.norm()),
                'absolute_change_of_inverse_spectral': float(torch.linalg.matrix_norm(inverse_difference, ord=2) / torch.linalg.matrix_norm(view_point, ord=-2)),
                'relative_change_of_inverse_spectral': float(torch.linalg.matrix_norm(inverse_difference, ord=2)),
                'norm_of_view_point': float(view_point.norm()),
                'norm_of_momentum': float(torch.linalg.matrix_norm(V, ord=-2).square()),
            },
            prefix='inverse_based_alignment'
        )



    # @torch.compile
    def _batch_propagate(self, batch_idx, batch):
        if self.task_step == 0:
            print(f"classes in the batch of task {self.task_idx}: {batch['label'].unique()}")

        # print([name for name, p in self.model.named_parameters() if p.requires_grad])


        output, acc, loss, logit = self.model.observe(batch)

        loss.backward()

        with torch.no_grad():
            grads = [p.grad.flatten() for p in self.model.parameters() if p.grad is not None]
            grad_norm = torch.cat(grads).norm()
            self.exp.log_metrics(
                {
                    'grad': float(grad_norm),
                    'logit': float(logit.norm(dim=-1).mean()),
                    **({'regression_target': float(batch['regression'].norm(dim=-1).mean())} if 'regression' in batch else {}),
                },
                prefix='norms',
                step=self.global_step
            )




        return output, acc, loss

    #@reloading
    def _train(self, epoch_idx, dataloader):
        """
        The train stage.

        Args:
            epoch_idx (int): Epoch index

        Returns:
            dict:  {"avg_acc": float}
        """
        self.model.train()
        meter = deepcopy(self.train_meter)
        meter.reset()
        step_per_epoch = len(dataloader)
        self.step_per_epoch = step_per_epoch
        if 'step_per_epoch' in self.config:
            step_per_epoch = min(step_per_epoch, self.config['step_per_epoch'])

        with tqdm(total=step_per_epoch) as pbar:
            for batch_idx, batch in enumerate(dataloader):
                if batch_idx >= step_per_epoch:
                    break

                # if (self.global_step < 10) or (self.global_step < 100 and self.global_step % 10 == 0):
                    # self._log_effective_rank()
                    # self._log_gradient_norm()

                self.model.train()
                if self.task_idx > 0 and self.task_step + 1 > self.config.get('inc_step', 1000000):
                    print(f"Early stop at step {self.task_step} for Task {self.task_idx}")
                    break
                self.exp.set_step(self.global_step)
                self.model.zero_grad(True)
                self.optimizer.zero_grad(True)
                self.optimizer.zero_update()
                if self.task_idx > 0 and getattr(self.model, 'stable_quadratic', False):
                    self.model.quadratic_step_lr = float(self.optimizer.param_groups[0]['lr'])
                output, acc, loss = self._batch_propagate(batch_idx, batch)

                if hasattr(self.model, 'after_backward'):
                    self.model.after_backward()

                if self.config['gradient_clip']:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1)

                self.optimizer.update()
                if hasattr(self.model, 'after_update'):
                    self.model.after_update()

                if self.config.get('theoretical_alignment_per_step', 5) > 0 and  self.task_step % self.config.get('theoretical_alignment_per_step', 5) == 0:
                    self._theoretical_forgetting()
                    if self.config.get('single_step_theoretical_forgetting', False):
                        self._theoretical_forgetting(True)
                    if self.global_step % 5 == 0:
                        self._log_inverse_based_alignment()
                    self.model.train()

                self.optimizer.step_accumulated_updates()
                if hasattr(self.model, 'after_step'):
                    self.model.after_step()
                if self.task_idx > 0 and self.dln_experiment is not None:
                    self.dln_experiment.record(self.model, self.task_step + 1, float(self.optimizer.param_groups[0]['lr']))
                pbar.update(1)

                meter.update("acc1", 100 * acc)
                meter.update("loss", loss.item())
                if self.warmup is not None and self.task_step < self.warmup_steps:
                    self.warmup.step()

                self.exp.log_metrics(
                    {
                        'loss': float(loss),
                        'acc1': float(acc)
                    },
                    prefix=f'task_{self.task_idx}_training',
                    step=self.global_step,
                    epoch=self.epoch_idx
                )
                if self.global_step % 1 == 0:
                    self._actual_forget()

                rezero_freq = self.config.get('rezero_freq', -1)
                if rezero_freq > 0 and self.task_step % rezero_freq == 0:
                    self._log_rezero(self.model)


                self.model.zero_grad(True)
                self.optimizer.zero_grad(True)
                self.optimizer.zero_update()
                self.global_step += 1
                self.task_step += 1

        return meter

    def _log_rezero(self, model: nn.Module = None):
        if model is None:
            model = self.model
        def rezero_stream(model: nn.Module):
            from core.model.backbone.mlp import ResidualConnection
            for m in model.modules():
                if isinstance(m, ResidualConnection):
                    assert hasattr(m, 'alpha')
                    yield m
        res = {}
        for i, m in enumerate(rezero_stream(model)):
            res[str(i)] = float(m.alpha)
        self.exp.log_metrics(
            res,
            prefix='rezero_alpha'
        )

    @torch.no_grad()
    def _actual_forget(self):
        if not self.config.get('actual_forgetting_per_step', 1):
            return
        res = self._validate(self.task_idx, loader=self.test_train_loader, batch_number=1, exclude_last=True)
        for t, (acc, loss) in enumerate(zip(res['per_task_acc'], res['per_task_loss'])):
            self.exp.log_metrics(
                {
                    'loss': float(loss),
                    'delta': float(loss - self.theoretical_forgetting['static'].losses[t]),
                    'acc1': float(acc) / 100
                },
                prefix=f'task_{t}_actual_forgetting',
                step=self.global_step,
                epoch=self.epoch_idx
            )

    def _potential_theoretical_alignment(self, lr, task_idx: int=None, hessian_trace=None, update_norm2=None, trace=None):
        if task_idx is None:
            data_task_idx = self.task_idx
        else:
            data_task_idx = task_idx
        dataloader = self.test_train_loader.get_loader(data_task_idx, 'train')
        if self.config.get('theoretical_alignment_per_step', 5) > 0:
            self._theoretical_alignment(lr, task_idx, hessian_trace, update_norm2)

    @torch.no_grad()
    def _actual_alignment(self, num_samples=10, task_idx: int=None, trace=None):
        """
            When next task is generated by random rotation, the expected alignment.
        """
        if task_idx is None:
            hos = self.hos
            task_idx = self.task_idx
        else:
            hos = self.frozen_hos[task_idx]
        model = hos.model
        dataloader = self.test_train_loader.get_loader(task_idx, 'train')
        grad_norm2s = []
        numerators = []
        with RequiresGradBackup(hos.model):
            # hos.model.classifiers.requires_grad_(False)
            hos.model.classifiers.requires_grad_(True)
            for _ in tqdm(range(num_samples), "Computing average gradient squared norms"):
                X, Y = self.get_training_batch(dataloader)
                model.zero_grad()
                dim = X.flatten(1).shape[-1]
                q, _ = torch.linalg.qr(torch.randn(dim, dim, device=X.device))
                q = (torch.randint(0, 2, size=[1]).item() * 2 - 1) * q
                for p in model.parameters():
                    p.update = 0
                for d in dataloader:
                    d["image"] = (q @ d['image'].to(q.device).flatten(1).T).T.reshape(d['image'].shape)
                    with torch.enable_grad():
                        model.zero_grad()
                        self._batch_propagate(None, d)
                        for p in model.parameters():
                            if p.grad is not None:
                                p.update = p.update + p.grad * len(d['image'])
                        
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        p.grad = p.update / len(dataloader.dataset) 
                        p.update = p.grad
                grad_norm2 = 0
                for m in model.modules():
                    if isinstance(m, nn.Linear) and m.weight.grad is not None:
                        grad_norm2 = grad_norm2 + m.weight.grad.flatten().norm() ** 2
                grad_norm2s.append(grad_norm2)

                with GradientBackup(model, True, keep_gradient_within=True):
                    for name, p in model.named_parameters():
                        p.update = None
                        if p.grad is not None:
                            p.update = p.grad
                    with torch.enable_grad():
                        _, normalized_gHg = hos.approximated_forgetting(X, Y, task_idx, verbose=True)
                    gHg = normalized_gHg * grad_norm2
                    numerators.append(gHg)


                model.zero_grad()

            dim_param = sum([p.numel() for p in model.backbone.parameters()] + [p.numel() for p in model.classifiers[task_idx].parameters()])
            grad_norm2 = torch.stack(grad_norm2s).flatten().mean()
            numerator = torch.stack(numerators).flatten().mean()
            if trace is None:
                X, Y = self.get_training_batch(dataloader)
                trace = hos.hessian_trace(X, Y, task_idx)

            def erank(matrix: torch.Tensor):
                return torch.linalg.matrix_norm(matrix, ord='nuc').square() / matrix.square().sum() 

            self.exp.log_metrics(
                {
                    'value': float(dim_param * numerator / (trace * grad_norm2)),
                    'update_norm2': float(grad_norm2) * (len(dataloader.dataset) / 2) ** 2,
                    'erank_data': float(erank(dataloader.get_Phi())),
                    'inv_erank_data': 1/float(erank(dataloader.get_Phi())),
                },
                prefix=f'actual_data_independent_alignment',
                step=self.global_step,
                epoch = self.epoch_idx
            )


    @torch.no_grad()
    def _theoretical_alignment(self, lr, task_idx: int=None, hessian_trace=None, update_norm2=None):

        print(f'task_idx={task_idx}')
        if task_idx is None:
            hos = self.hos
            task_idx = self.task_idx
        else:
            hos = self.frozen_hos[task_idx]
        dataloader = self.test_train_loader.get_loader(task_idx, 'train')
        try:
            k, deviation = dataloader.whitener.k, dataloader.whitener.deviation
        except:
            k, deviation = float('nan'), float('nan')
        with RequiresGradBackup(hos.model):
            # hos.model.classifiers.requires_grad_(False)
            hos.model.classifiers.requires_grad_(True)

            # print("Hessian wrt:", [name for name, p in hos.model.named_parameters() if p.requires_grad])

            X, Y = self.get_training_batch(dataloader)
            X: torch.Tensor; Y: torch.Tensor
            data = self.get_training_data(dataloader)
            effective_rank, trace, trace_squared, top_eigv = hos.hessian_effective_rank(X, Y, task_idx, verbose=True, trace=hessian_trace)

            dim_x =  X.flatten(1).shape[1]
            model: Finetune = hos.model
            dim_param = sum([p.numel() for p in model.backbone.parameters()])
            if update_norm2 is None:
                res_tuple = hos.expected_new_task_update_norm2_upperbound(task_idx, k, deviation, verbose=True, data=data, logger=self.exp, Phi=dataloader.get_Phi())
                update_norm2, data_independent_term, data_dependent_term, erank_term1, erank_term2, other = res_tuple
                self.exp.log_metrics(
                    {
                        'bound': float(update_norm2),
                        'data_independent_term': float(data_independent_term),
                        'data_dependent_term': float(data_dependent_term)
                    },
                    prefix=f'task_expected_update_norm2',
                    step=self.global_step,
                    epoch = self.epoch_idx
                )
                self.exp.log_metrics(
                    {
                        'data_independent_term1': float(erank_term1),
                        'data_dependent_term2': float(erank_term2),
                    },
                    prefix=f'erank_denominator',
                    step=self.global_step,
                    epoch = self.epoch_idx
                )

                update_norm2, data_independent_term, data_dependent_term, _, _ = (lr ** 2 * t for t in res_tuple[:-1])

            pred: torch.Tensor = hos.model(data['image'])
            relative_mse_loss = (data['regression'] - pred).square().mean() / data['regression'].square().mean()
            print(data['regression'])
            print(pred)



            normalized_trace = (trace * (len(dataloader.dataset) / 2))
            normalized_update_norm2 = update_norm2 / lr ** 2
            tighter_alignment_lower_bound =   dim_param * normalized_trace * ((k * (1 - deviation) / dim_x) * 1 / effective_rank + erank_term1 / normalized_trace**2) / normalized_update_norm2
            simpler_alignment_lower_bound = k * (1 - deviation) *  (dim_param / dim_x) * normalized_trace / effective_rank / normalized_update_norm2
            other_bounds = {}
            if 'target_agnostic_part' in other:
                target_agnostic_bound = (dim_param + sum(p.numel() for p in hos.model.classifiers[task_idx].parameters())) * other['target_agnostic_part']
                other_bounds['alignment_lowerbound_target_agnostic'] = target_agnostic_bound
            if 'tightened_target_agnostic_part' in other:
                tightened_target_agnostic_bound = (dim_param + sum(p.numel() for p in hos.model.classifiers[task_idx].parameters())) * other['tightened_target_agnostic_part']
                other_bounds['alignment_lowerbound_tightened_target_agnostic'] = tightened_target_agnostic_bound
            if 'tightened2_target_agnostic_part' in other:
                tightened2_target_agnostic_bound = (dim_param + sum(p.numel() for p in hos.model.classifiers[task_idx].parameters() if p.requires_grad)) * other['tightened2_target_agnostic_part']
                other_bounds['alignment_lowerbound_tightened2_target_agnostic'] = tightened2_target_agnostic_bound
            if 'tightened3_target_both_parts' in other:
                tightened2_target_agnostic_bound = (dim_param + sum(p.numel() for p in hos.model.classifiers[task_idx].parameters() if p.requires_grad)) * other['tightened3_target_both_parts']
                other_bounds['alignment_lowerbound_tightened3'] = tightened2_target_agnostic_bound

            print(other_bounds)

            self.exp.log_metrics(
                {
                    'hessian_effective_rank': float(effective_rank),
                    'hessian_trace': float(trace),
                    'hessian_top_eigenvalue': float(top_eigv),
                    'squared_hessian_trace': float(trace_squared),
                    'alignment_lower_bound_tighter': float(tighter_alignment_lower_bound),
                    'alignment_lower_bound_simpler': float(simpler_alignment_lower_bound),
                    'relative_mse_loss': float(relative_mse_loss),
                    **other_bounds
                },
                prefix=f'task_{task_idx}',
                step=self.global_step,
                epoch=self.epoch_idx
            )


    # @torch.compile
    @torch.no_grad()
    def _theoretical_forgetting(self, single_step=False):
        torch.cuda.synchronize()
        self.model.eval()
        torch.cuda.synchronize()
        for t, loader in enumerate(self.test_train_loader.get_loader(self.task_idx, 'test')[:-1]):
            frozen_model = self.frozen_hos[t].model

            for frozen_p in frozen_model.parameters():
                frozen_p.update = None

            for name, p in self.model.named_parameters():
                if hasattr(p, 'update'):
                    try:
                        frozen_p = frozen_model.get_parameter(name)
                    except:
                        frozen_p = None
                    if frozen_p is not None and hasattr(p, 'update') and p.update is not None:
                        if not hasattr(frozen_p, "update") or frozen_p.update is None:
                            frozen_p.update = 0
                        if single_step:
                            frozen_p.update = p.update
                        else:
                            frozen_p.update = p.data + p.update - frozen_p.data # directly computing the difference is more robust than accumulating updates, when `_theoretical_forgetting` is not called every step. 

            X, Y = self.get_training_batch(loader)
            if self.task_step % self.config.get('approximation_freq', 1) == 0:
                self.model.current_inference_task = t
                prefix = "" if not single_step else "single_step_"
                random_forgetting, trace, _ = self.hos.random_forgetting(X, Y, t, verbose=True)
                approx_forgetting, normalized_undivided_second_order_forgetting = self.hos.approximated_forgetting(X, Y, t, prefix, verbose=True, step=self.global_step)
                random_frozen_forgetting, frozen_trace, update_norm2 = self.frozen_hos[t].random_forgetting(X, Y, t, verbose=True)
                frozen_approx_forgetting, normalized_undivided_second_order_frozen_forgetting = self.frozen_hos[t].approximated_forgetting(X, Y, t, prefix + "frozen_", verbose=True, step=self.global_step)
                dim = self.frozen_hos[t].parameter_count()
                self.theoretical_forgetting['random'].update(t, random_forgetting)
                self.theoretical_forgetting['approximated'].update(t, approx_forgetting)
                self.theoretical_forgetting['frozen_approx'].partially_synchronize(t, frozen_approx_forgetting)
                alignment_log_scale = float(dim * normalized_undivided_second_order_frozen_forgetting / frozen_trace)
                # print(prefix + 'frozen_approximated_alignment:',  float(dim * normalized_undivided_second_order_frozen_forgetting / frozen_trace))
                # first_order, second_order, gHg, g_norm2 = self.frozen_hos[t].approximated_forgetting(X, Y, t, prefix + "frozen_", verbose='very')
                # print(prefix + 'frozen_approximated_actual:',  float(second_order * 2))
                # print(prefix + 'frozen_approximated_random:',  float(random_frozen_forgetting * 2))
                # print(prefix + 'frozen_approximated_first:', float(first_order))
                # print(prefix + 'update_norm:', float(g_norm2))
                # print(prefix + 'dim:', dim, 'layer:', dim / 784**2)
                self.exp.log_metrics(
                    {
                        prefix + 'random_forget': float(self.theoretical_forgetting['random'].losses[t]),
                        prefix + 'approximated_forget': float(self.theoretical_forgetting['approximated'].losses[t]),
                        prefix + 'frozen_approximated_forget': float(self.theoretical_forgetting['frozen_approx'].losses[t]),
                        prefix + 'random_forget_delta': float(self.theoretical_forgetting['random'].delta[t]),
                        prefix + 'random_frozen_forget_delta': float(random_frozen_forgetting),
                        prefix + 'approximated_forget_delta': float(self.theoretical_forgetting['approximated'].delta[t]),
                        prefix + 'frozen_approximated_forget_delta': float(self.theoretical_forgetting['frozen_approx'].delta[t]),
                        prefix + 'approximated_alignment': float(dim * normalized_undivided_second_order_forgetting / trace),  # dim * (delta^T H delta / ||delta||^2) / trace(H)
                        prefix + 'frozen_approximated_alignment': float(dim * normalized_undivided_second_order_frozen_forgetting / frozen_trace),  # dim * (delta^T H delta / ||delta||^2) / (trace(H))
                        prefix + 'frozen_approximated_alignment×update_norm2': float(dim * normalized_undivided_second_order_frozen_forgetting / frozen_trace * update_norm2),
                        **({prefix + 'frozen_approximated_alignment_log10': log10(alignment_log_scale)} if alignment_log_scale > 0 else {}),  # dim * (delta^T H delta / ||delta||^2) / (trace(H))
                    },
                    prefix=f'task_{t}',
                    step=self.global_step,
                    epoch=self.epoch_idx
                )

                if self.task_step <= 1 and not self.config.get('no_theoretical_alignment', False):
                    self._potential_theoretical_alignment(self.scheduler.get_last_lr()[0], t, hessian_trace=frozen_trace)

            spectrum_plot_freq = self.config.get('spectrum_plot_freq', 20)
            if spectrum_plot_freq > 0 and self.task_idx > 0 and (self.task_step % spectrum_plot_freq == 0) and not single_step:
                print(f"Plotting, global_step={self.global_step}")
                for alignment_with in ['grad', 'update']:
                    for tag, method, kwargs in [
                        (" ", "projection_density", {'n_v': 3}),
                        # (" (TopN) ", "projection_density_by_topn", {'top_n': 40, 'normalized_undivided_second_order_forgetting': normalized_undivided_second_order_forgetting})
                    ]:
                        for name, p in self.model.named_parameters():
                            try:
                                frozen_p = frozen_model.get_parameter(name)
                                if alignment_with == 'grad':
                                    frozen_p.grad = p.grad
                                else:
                                    frozen_p.grad = frozen_p.update
                            except: pass
                        eigenvalues, weights = getattr(self.frozen_hos[t], method)(X, Y, t, **kwargs)
                        frozen_model.zero_grad(True)
                        # self.exp.log_image(
                            # name=f"Projection Density{tag}of Task {self.task_idx}",
                            # image_data=get_esd_plot(eigenvalues, weights),
                            # image_channels='first',
                            # step=self.global_step,
                        # )
                        # self.exp.log_image(
                            # name=f"Projection CDF{tag}of Task {self.task_idx}",
                            # image_data=get_cdf_plot(eigenvalues, weights),
                            # image_channels='first',
                            # step=self.global_step,
                        # )
                        if self.config.get('dump_path', None) is not None:
                            prefix = os.path.join(self.config['dump_path'], f'Projection_task{self.task_idx}_{self.task_step}')
                        else:
                            prefix = None
                        if prefix is not None:
                            torch.save(eigenvalues, prefix + f'_{alignment_with}_eigenvalues.pth')
                            torch.save(weights, prefix + f'_{alignment_with}_weights.pth')
                    
                        y, x = cdf_generate(eigenvalues, weights)

                        self.exp.log_curve(
                            name=f"Projection CDF{tag}of Task {self.task_idx} ({alignment_with}) (vector)",
                            x=x, y=y,
                            step=self.global_step
                        )

                        # self.exp.log_image(
                            # name=f"Net Projection CDF{tag}of Task {self.task_idx}",
                            # image_data=get_cdf_plot(eigenvalues, weights, weighted_by_self=True),
                            # image_channels='first',
                            # step=self.global_step,
                        # )
                        y, x = cdf_generate(eigenvalues, weights, weighted_by_self=True)
                        if prefix is not None:
                            torch.save(y, prefix + f'_{alignment_with}_Contribution_cdf.pth')
                            torch.save(x, prefix + f'_{alignment_with}_Contribution_cdf_grids.pth')
                        self.exp.log_curve(
                            name=f"Net Projection CDF{tag}of Task {self.task_idx} ({alignment_with}) (vector)",
                            x=x, y=y,
                            step=self.global_step
                        )
                        gc.collect()
                        torch.cuda.empty_cache()


        if self.global_step % 10 == 0 and self.task_idx > 0:
            self.exp.flush()
        torch.cuda.synchronize()


    def megabatch(self, dataloader, n: int):
        X, Y = [], []
        for i, batch in enumerate(dataloader):
            X.append(batch['image'])
            Y.append(batch['label'])
            if (i+1) % n == 0 or i + 1 >= len(dataloader):
                output = {
                    'image': torch.cat(X, dim=0),
                    'label': torch.cat(Y, dim=0)
                }
                X, Y = [], []
                yield output

    def binomial_statistics(self, task_idx, loader: DataLoader=None):
        if loader is None:
            loader = self.test_train_loader.get_loader(task_idx=task_idx, mode='train')

        self.model.eval()
        with torch.no_grad():
            with BinomialStatisticsController(self.binomial_args):
                X, Y = self.get_training_batch(loader)
                self.model(X)


    #@reloading
    def _validate(self, task_idx, loader=None, batch_number=None, exclude_last=False):
        if task_idx > 0 and getattr(self.model, 'stable_quadratic', False):
            # Normalized quadratic state is not a physical nonlinear network to validate.
            return dict(avg_acc=0., avg_loss=float('nan'), per_task_acc=[0.]*(task_idx+1),
                        per_task_loss=[float('nan')]*(task_idx+1))
        if loader is None:
            loader = self.test_loader
        dataloaders = loader.get_loader(task_idx, mode='test')
        if exclude_last:
            dataloaders = dataloaders[:-1]

        self.model.eval()
        total_meter = deepcopy(self.test_meter)
        meter = deepcopy(self.test_meter)


        total_meter.reset()
        meter.reset()

        per_task_acc = []
        per_task_loss = []
        with torch.no_grad():
            for t, dataloader in enumerate(dataloaders):
                if hasattr(self.model, 'current_inference_task'):
                    self.model.current_inference_task = t
                meter.reset()
                for batch_idx, batch in enumerate(dataloader):
                    output, acc, loss = self.model.inference(batch)
                    meter.update("acc1", 100 * acc)
                    total_meter.update("acc1", 100 * acc)

                    meter.update("loss", loss)
                    total_meter.update("loss", loss)

                    if batch_number is not None and batch_idx >= batch_number:
                        break

                per_task_acc.append(round(meter.avg("acc1"), 2))
                per_task_loss.append(round(float(meter.avg("loss")), 4))

        return {"avg_acc" : round(total_meter.avg("acc1"), 2), "avg_loss": float(total_meter.avg("loss")), "per_task_acc" : per_task_acc, "per_task_loss": per_task_loss}
