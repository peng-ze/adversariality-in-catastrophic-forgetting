import os
import random
import yaml
import re
import argparse
from typing import Any
import torch
from torch import tensor, Tensor 
from copy import deepcopy

def get_cur_path():
    """Get the absolute path of current file.

    Returns: The absolute path of this file (Config.py).

    """
    return os.path.dirname(__file__)


DEFAULT_FILE = os.path.join(get_cur_path(), "default.yaml")

class Config(object):
    """ The config parser of `LibContinual`
    `Config` is used to parser *.yaml, console params to python dict. The rules for resolving merge conflicts are as follow

    1. The merging is recursive, if a key is not be specified, the existing value will be used.
    2. The merge priority is: console params > run_*.py > user defined yaml (/LibContinual/config/*.yaml) > default.yaml(/LibContinual/core/config/*.yaml)
    """

    def __init__(self, config_file=None):
        """Initializing the parameter dictionary, completes the merging of all parameter.
        
        Args:
            config_file: Configuration file name. (/LibContinual/config/*.yaml)
        """
        self.config_file = config_file
        self.default_dict = self._load_config_files(DEFAULT_FILE)
        self.file_dict = self._load_config_files(config_file)
        self.console_dict = self._load_console_dict()
        self.config_dict, self._unmodified_config_dict = self._merge_config_dict()

    def get_config_dict(self):
        """ Return the merged dict.

        Returns:
            dict: A dict of LibContinual setting.
        """
        return self.config_dict
    def _get_unmodified_config_dict(self):
        """ Return the merged dict.

        Returns:
            dict: A dict of LibContinual setting.
        """
        return self._unmodified_config_dict


    @staticmethod
    def _load_config_files(config_file):
        """Parse a YAML file.
        
        Args:
            config_file (str): Path to yaml file.
    
        Returns:
            dict: A dict of LibContinual setting.
        """
        config_dict = dict()
        loader = yaml.SafeLoader
        loader.add_implicit_resolver(
            "tag:yaml.org,2002:float",
            re.compile(
                """^(?:
                     [-+]?[0-9][0-9_]*\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                    |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
                    |\\.[0-9_]+(?:[eE][-+][0-9]+)?
                    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
                    |[-+]?\\.(?:inf|Inf|INF)
                    |\\.(?:nan|NaN|NAN))$""",
                re.X,
            ),
            list("-+0123456789."),
        )

        if config_file is not None:
            with open(config_file, "r", encoding="utf-8") as fin:
                config_dict.update(yaml.load(fin.read(), Loader=loader))
        config_file_dict = config_dict.copy()
        for include in config_dict.get("includes", []):
            with open(os.path.join("./config/", include), "r", encoding="utf-8") as fin:
                config_dict.update(yaml.load(fin.read(), Loader=loader))
        if config_dict.get("includes") is not None:
            config_dict.pop("includes")
        config_dict.update(config_file_dict)
        return config_dict

    @staticmethod
    def _load_console_dict():
        """Parsing command line parameters
        
        Returns:
            dict: A dict of LibContinual console setting.
        """
        pass

    @staticmethod
    def _update(dic1, dic2):
        """Merge dictionaries.

        Used to merge two dictionaries (profiles), `dic2` will overwrite the value of the same key in `dic1`.

        
        Args:
            dic1 (dict): The dict to be overwritten. (low priority)
            dic2 (dict): The dict to overwrite. (high priority)

        Returns:
            dict: Merged dict.
        """

        if dic1 is None:
            dic1 = dict()

        if dic2 is not None:
            for k in dic2.keys():
                dic1[k] = dic2[k]
        return dic1
    
    def _debug_mode(self, config_dict: dict):
        config_dict['project_name'] = 'garbage'
        return config_dict

    def _modify_dict(self, config_dict: dict):
        """
            wrap learning rate with Tensor to avoid recompilation
            see https://pytorch.org/tutorials/recipes/compiling_optimizer_lr_scheduler.html
        """
        config_dict = deepcopy(config_dict)
        optim_kwargs = config_dict.get('optimizer', {}).get('kwargs')

        if 'lr' in optim_kwargs:
            if 'inc_lr' not in optim_kwargs or optim_kwargs['inc_lr'] < 0:
                optim_kwargs['inc_lr'] = optim_kwargs['lr']
            if 'init_lr' not in optim_kwargs or optim_kwargs['init_lr'] < 0:
                optim_kwargs['init_lr'] = optim_kwargs['lr']

        for key in ['lr', 'inc_lr', 'init_lr']:
            if key in optim_kwargs and not isinstance(optim_kwargs[key], Tensor):
                    optim_kwargs[key] = torch.tensor(optim_kwargs[key])

        if config_dict['seed'] < 0:
            config_dict['seed'] = random.randint(0, 100000)

        if 'debug' in config_dict and config_dict['debug']:
            print("Debug mode: on")
            config_dict = self._debug_mode(config_dict)
        
        return config_dict


    def _merge_config_dict(self):
        """Merge all dictionaries. Merge rules are as follow

        1. The merging is recursive, if a key is not be specified, the existing value will be used.
        2. The merge priority is: console params > run_*.py > user defined yaml (/LibContinual/config/*.yaml) > default.yaml(/LibContinual/core/config/*.yaml)
        
        Returns:
            dict: A complete dict of LibContinual setting.
        """

        config_dict = dict()
        config_dict = self._update(config_dict, self.default_dict)
        config_dict = self._update(config_dict, self.file_dict)
        config_dict = self._update(config_dict, self.console_dict)

        return self._modify_dict(config_dict), config_dict

    def _add_arugments(self, parser: argparse.ArgumentParser, args: dict[str, Any], prefix=''):
        for k, v in args.items():
            arg_name = os.path.join(prefix, k)
            if isinstance(v, dict):
                subparser = parser.add_argument_group(k)
                self._add_arugments(subparser, v, arg_name)
                continue
            if isinstance(v, Tensor):
                arg_type = float 
            elif v is None:
                arg_type = str
            else:
                arg_type = type(v)
            parser.add_argument('--'+arg_name.replace('_', '-').replace('/', '.'), type=arg_type, default=v)
        return parser

    def _subparser(self, parser: argparse.ArgumentParser):
        subparsers_action = None
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                subparsers_action = action
                break

        if subparsers_action:
            # 获取所有 subparser 的名称和对应的解析器
            res: dict[str, argparse.ArgumentParser] = {}
            subparsers = subparsers_action.choices
            for name, subparser in subparsers.items():
                res[name] = subparser
            return res
        return None

        
    def _tree_args(self, args: dict[str, Any]):
        res = {}
        for k, v in args.items():
            name_tokens = k.split('.', 1)
            first_token = name_tokens[0]
            if len(name_tokens) == 1:
                res[first_token] = v
            else:
                if first_token not in res:
                    res[first_token] = {}
                res[first_token][name_tokens[1]] = v 
        for k in res.keys():
            if isinstance(res[k], dict):
                res[k] = self._tree_args(res[k])
        return res


    def parse_args(self, parser: argparse.ArgumentParser):
        args = parser.parse_args()
        return self._tree_args(vars(args))
        
    def get_parser(self, **kwargs):
        parser = argparse.ArgumentParser()
        parser.add_argument('--config', type=str, default=None)
        parser.add_argument("--workspace-name", type=str, default='hellway')
        parser.add_argument("--project-name", type=str, required=True)
        parser.add_argument("--compile", action='store_true')
        parser.add_argument("--reload", action='store_true')
        parser.add_argument("--comment", type=str, default=None)
        parser.add_argument("--gradient-clip", action='store_true')
        parser.add_argument("--experiment-name", "--name", type=str, required=True)
        parser.add_argument("--sub-name", type=str, default="")
        parser.add_argument("--debug", action='store_true')
        parser.add_argument("--predefined-class-map", action='store_true')
        parser.add_argument("--save", type=str, default=None)

        self._add_arugments(parser, self._get_unmodified_config_dict())
        self._add_arugments(parser, kwargs)

        return parser

    def _isomorphic(self, a: dict[str, Any], b: dict[str, Any]):
        for k in a.keys():
            assert k in b, (k, b)
            if isinstance(a[k], dict):
                assert isinstance(b[k], dict)
                self._isomorphic(a[k], b[k])
                continue
            if isinstance(a[k], Tensor) and not isinstance(b[k], Tensor):
                b[k] = tensor(b[k], dtype=a[k].dtype)

    def parse_variations(self, **kwargs):
        parser = self.get_parser(**kwargs)
        res = self.parse_args(parser)
        self._isomorphic(self._get_unmodified_config_dict(), res)
        self._unmodified_config_dict = res
        self.config_dict = self._modify_dict(res)
        return self.config_dict