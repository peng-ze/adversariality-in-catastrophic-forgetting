import comet_ml
import torch
from torch import nn, Tensor
from reloading import reloading
from copy import deepcopy
from ..utils import get_taskwise_args
from ..model.backbone.skip_connections import BinomialEnder, BinomialArgs, continua_binomial

def reloading(x): return x

class MSEClassificationLoss(nn.Module):
    def __init__(self, label_smoothing=0.0, target_scaling=1.0):
        super(MSEClassificationLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.label_smoothing = label_smoothing
        self.target_scaling = target_scaling ** 1.2

    def _smooth_label(self, label_one_hot: Tensor):
        if self.label_smoothing > 0:
            num_classes = label_one_hot.shape[-1]
            smooth_value = self.label_smoothing / num_classes
            label_one_hot = label_one_hot * (1 - self.label_smoothing) + smooth_value
        return label_one_hot

    def forward(self, outputs, targets, data: dict[str, Tensor]=None):
        # Assume outputs are probabilities (after softmax)
        # If outputs are logits, apply softmax:
        # outputs = torch.softmax(outputs, dim=1)

        # One-hot encode the targets
        if data is not None and 'regression' in data:
            regression_targets = data['regression']
        elif len(targets.shape) > 1:
            regression_targets = targets
        else:
            assert (targets >= 0).all()
            targets_one_hot = torch.nn.functional.one_hot(targets.long(), num_classes=outputs.size(1)).type(torch.get_default_dtype())
            regression_targets = self._smooth_label(targets_one_hot)

        # Compute the MSE loss between the output probabilities and one-hot encoded targets
        assert outputs.shape == regression_targets.shape, f"Outputs shape {outputs.shape} does not match targets shape {regression_targets.shape}"
        assert not outputs.isnan().any()
        assert not regression_targets.isnan().any()
        loss = self.mse_loss(outputs / self.target_scaling, regression_targets / self.target_scaling) # * outputs.shape[-1] #TODO: Add scaling to normalization
        assert not loss.isnan().any()
        return loss

class LabelTypeModifier(nn.Module):
    def __init__(self, criterion: nn.Module, label_dtype=torch.long):
        super().__init__()
        self.label_dtype = label_dtype
        self.criterion = criterion

    def forward(self, x, y, *args, **kwargs):
        return self.criterion(x, y.type(self.label_dtype), *args, **kwargs)


class Classifier(nn.Linear):
    def __init__(self, in_features, out_features, bias = True, device=None, dtype=None, hidden_layers_only=False):
        super().__init__(in_features, out_features, bias, device, dtype)
        self.hidden_layers_only = hidden_layers_only

        if hidden_layers_only:
            self.alpha = nn.Parameter(torch.tensor([1.0], device=device, dtype=dtype)) 
        else:
            self.alpha = 1.0
        self.requires_grad_(True)

    # def requires_grad_(self, requires_grad = True):
        # if not self.hidden_layers_only:
            # return super().requires_grad_(requires_grad)
        # else:
            # self.weight.requires_grad_(False)
            # self.alpha.requires_grad_(requires_grad)
            # return self

    def forward(self, input):
        # if self.hidden_layers_only:
            # assert not self.weight.requires_grad
        return super().forward(input) * self.alpha

class Finetune(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim, identical_classifier_initialization=False, pass_classifier=False,num_class=None, hidden_layers_only=False, binomial_args: BinomialArgs=None, **kwargs):
        super().__init__()
        assert binomial_args is not None
        self.backbone = backbone
        self.feat_dim = feat_dim
        self.num_class = num_class
        self.id_cls_init = identical_classifier_initialization
        self.pass_classifier = pass_classifier
        self.share_classifier = kwargs.get('share_classifier', False)
        self.binomial_args = binomial_args
        self.no_classifier = kwargs.get('no_classifier', False)
        assert not (self.pass_classifier and self.id_cls_init)
        if self.id_cls_init:
            self.classifier_prototype = Classifier(int(feat_dim), int(num_class), hidden_layers_only=hidden_layers_only, bias=self.has_bias)
            self.classifier_prototype.requires_grad_(False)
            if self.no_classifier:
                nn.init.eye_(self.classifier_prototype.weight)
        self.init_loss_fn = self._get_loss(
            get_taskwise_args(kwargs, 'loss_fn', 0, 'CrossEntropyLoss'),
            get_taskwise_args(kwargs, 'loss_args', 0, {}),
            kwargs.get('label_smoothing', 0),
        )
        self.inc_loss_fn = self._get_loss(
            get_taskwise_args(kwargs, 'loss_fn', 1, 'CrossEntropyLoss'),
            get_taskwise_args(kwargs, 'loss_args', 1, {}),
            kwargs.get('label_smoothing', 0)
        )
        self.classifiers = nn.ModuleList([])
        self.device = kwargs['device']
        self.kwargs = kwargs
        self.current_inference_task = 0
        self.task_idx = 0
        self.hidden_layers_only = hidden_layers_only
        if binomial_args is not None:
            self.binomial_ender = BinomialEnder(binomial_args)
        else:
            self.binomial_ender = None
    @property
    def will_binomial_be_activated(self):
        if self.binomial_args is None:
            return False
        return self.binomial_args.will_be_activated
    @property
    def has_bias(self):
        return not self.will_binomial_be_activated and False

    def _get_class_interval(self, task_idx: int=None):
        if task_idx is None:
            task_idx = self.task_idx
        if task_idx == 0:
            return 0, self.kwargs['init_cls_num']
        else:
            return self.kwargs['init_cls_num'] + (task_idx - 1) * self.kwargs['inc_cls_num'], self.kwargs['init_cls_num'] + task_idx * self.kwargs['inc_cls_num'] 

    def get_loss_fn(self, task_idx: int):
        if task_idx == 0:
            return self.init_loss_fn
        else:
            return self.inc_loss_fn 

    @property
    def _loss_fn(self):
        return self.get_loss_fn(self.task_idx)

    def _get_loss(self, loss_name: str, loss_args: dict = {}, label_smoothing=0):
        if loss_name == 'CrossEntropyLoss':
            return LabelTypeModifier(nn.CrossEntropyLoss(reduction='mean', label_smoothing=label_smoothing), torch.long)
        else:
            return eval(loss_name)(**loss_args)
    
    @reloading
    def observe(self, data, task_id=None):
        if task_id is None:
            task_id = -1
        x, y = data['image'], data['label']
        x = x.to(self.device)
        y = y.to(self.device)

        # assert any([p.requires_grad for p in self.classifiers[task_id].parameters()]), task_id

        logit = self.classifiers[task_id](self.backbone(x)['features'])    
        if isinstance(self._loss_fn, MSEClassificationLoss):
            loss = self._loss_fn(logit, y, data)
        else:
            loss = self._loss_fn(logit, y.type(torch.long))

        pred = torch.argmax(logit, dim=1)
        if len(y.shape) > len(pred.shape):
            y = torch.argmax(y, dim=-1)

        acc = torch.sum(pred == y).item()
        return pred, acc / x.size(0), loss, logit

    @reloading
    def inference(self, data):
        x, y = data['image'], data['label']
        x = x.to(self.device)
        y = y.to(self.device)
        
        task_id = self.current_inference_task if self.current_inference_task is not None else -1

        logit = self.classifiers[task_id](self.backbone(x)['features'])  
        logit = self.classifiers[task_id](self.backbone(x)['features'])    
        if isinstance(self._loss_fn, MSEClassificationLoss):
            loss = self._loss_fn(logit, y, data)
        else:
            loss = self._loss_fn(logit, y.to(torch.long))

        pred = torch.argmax(logit, dim=1)
        if len(y.shape) > len(pred.shape):
            y = torch.argmax(y, dim=-1)

        acc = torch.sum(pred == y).item()
        return pred, acc / x.size(0), loss

    def forward(self, x):
        task_id = self.current_inference_task if self.current_inference_task is not None else -1
        # assert all([not next(c.parameters()).requires_grad for c in self.classifiers]), task_id
        if self.binomial_ender is not None:
            res = self.binomial_ender(continua_binomial(self.backbone(x)['features'], self.classifiers[task_id]))
        else:
            res = self.classifiers[task_id](self.backbone(x)['features'])
        return res
        

    def _init_last_classifier(self):
        if self.no_classifier:
            nn.init.eye_(self.classifiers[-1].weight)
            self.classifiers[-1].requires_grad_(False)
            return
        if self.id_cls_init or self.pass_classifier:
            if self.id_cls_init:
                source_classifier = self.classifier_prototype
            elif len(self.classifiers) >= 2:
                source_classifier = self.classifiers[-2]
            else:
                source_classifier = None
            if source_classifier is not None:
                for name, p in self.classifiers[-1].named_parameters():
                    p.data.copy_(source_classifier.get_parameter(name).data)

    def _get_classifier_dim(self, train_loader):
        if hasattr(train_loader, 'task_config'):
            if train_loader.task_config.class_space_size is not None:
                return train_loader.task_config.class_space_size
            else:
                return train_loader.task_config.num_classes
        else:
            return self.num_class
    
    def before_task(self, task_idx, buffer, train_loader, test_loaders):
        self.task_idx = task_idx
        for c in self.classifiers:
            c.requires_grad_(False)
        num_classes = self._get_classifier_dim(train_loader)
        if self.share_classifier and len(self.classifiers) > 0:
            shared = self.classifiers[0]
            if shared.out_features != num_classes:
                raise ValueError('share_classifier requires the same output dimension for every task')
            # Aliasing preserves task indexing; named_parameters() deduplicates
            # the shared head and retains its original classifiers.0 name.
            self.classifiers.append(shared)
            shared.requires_grad_(self.training and not self.no_classifier)
            return
        self.classifiers.append(Classifier(self.feat_dim, num_classes, device=next(self.backbone.parameters()).device, hidden_layers_only=self.hidden_layers_only, bias=self.has_bias))
        self._init_last_classifier()
        if not self.training:
            self.classifiers[-1].requires_grad_(False)

    def eval(self):
        # self.classifiers.requires_grad_(False)
        return super().eval()
    def train(self, mode: bool = True):
        # self.classifiers.requires_grad_(False)
        if mode and len(self.classifiers) > 0:
            self.classifiers[-1].requires_grad_(True)
        return super().train(mode)

    def after_task(self, task_idx, buffer, train_loader, test_loaders):
        pass
    
    def get_parameters(self, config):
        train_parameters = []
        train_parameters.append({"params": self.backbone.parameters()})
        train_parameters.append({"params": self.classifiers.parameters()})
        return train_parameters

    def clone(self):
        res = deepcopy(self)
        res.zero_grad()
        res.classifiers.requires_grad_(self.share_classifier and not self.no_classifier)
        assert res.classifiers is not self.classifiers
        for p, pp in zip(res.parameters(), self.parameters()):
            if hasattr(p, 'update'):
                delattr(p, 'update')
            assert p is not pp
            assert p.data is not pp.data
        return res

        
