from reloading  import reloading
import torch

do_reload = True
do_compile = True

def my_compile():
    if do_compile:
        return torch.compile
    else:
        return lambda x: x

def my_reloading():
    if do_reload:
        return reloading
    else:
        return lambda x: x
