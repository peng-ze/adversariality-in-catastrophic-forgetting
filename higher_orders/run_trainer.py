import sys

sys.dont_write_bytecode = True

import comet_ml
import torch

import os
from core.config import Config
from core import Trainer
import time
from argparse import ArgumentParser

def get_config_parser():
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser

def main(rank, config):
    begin = time.time()
    trainer = Trainer(rank, config)
    trainer.train_loop()
    print("Time cost : ",time.time()-begin)

if __name__ == "__main__":
    # config = Config("./config/der.yaml").get_config_dict()
    # config = Config("./config/eraml.yaml").get_config_dict()
    # config = Config("./config/erace.yaml").get_config_dict()
    
    # config = Config("./config/icarl.yaml").get_config_dict()
    # config = Config("./config/InfLoRA.yaml").get_config_dict()    
    config_parser = get_config_parser()
    config_args, _ = config_parser.parse_known_args()

    config = Config(config_args.config).parse_variations()  
    if config.get('dln_output'):
        from core.utils.dln_run_manifest import prepare_dln_run
        if not prepare_dln_run(config):
            sys.exit(0)
        # Match the paired DLN reference runs without reduced-precision TF32 products.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if config.get('default_dtype', 'float') == 'float':
        torch.set_default_dtype(torch.float32)
    elif config['default_dtype'] == 'double':
        torch.set_default_dtype(torch.float64)
    else:
        raise NotImplementedError(config['default_dtype'])
    print("Default dtype:", str(torch.get_default_dtype()))

    if config["n_gpu"] > 1:
        pass
        os.environ["CUDA_VISIBLE_DEVICES"] = config["device_ids"]
    else:
        main(0, config)
