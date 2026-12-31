# Codes of "On the Implicit Adversariality behind Catastrophic Forgetting in Deep Continual Learning"

## Dependencies

Use
```bash
git clone --recursive git@github.com:peng-ze/adversariality-in-catastrophic-forgetting.git
```
to clone along with all submodules.

Then use
```bash
pip install -r requirements.txt
```
to install all dependencies.

Register an account at [CometML](https://www.comet.com) and log in locally:
```bash
comet login
```

## Existence of Adversarial Alignment



```bash
cd libcontinual

# Vision tasks only; results will be available at  https://www.comet.com/adversarial_alignment/cv and output/cv
MODELS=resnet18 bash scripts/cv.sh
MODELS=mixer bash scripts/cv.sh
MODELS=vit_small bash scripts/cv.sh

# Vision-Language cross-modal tasks; results will be available at https://www.comet.com/adversarial_alignment/cvnlp and output/cvnlp
bash scripts/cvnlp.sh # MLP-Mixer
bash scripts/cvnlp_vit.sh # ViT

# Synthetic data with DLN; results will be available at https://www.comet.com/adversarial_alignment/phase_transition and output/dln 
bash scripts/random_rotate_dln_alignment_phase_transition.sh
```


### Plotting

After running the above experiment codes, use the following commands to generate the figures used in the paper:
```bash
cd diagrams3
bash replot.sh
```
Internet connection and `comet` login is required to download metrics recorded in experiments.

Plotting results can be found under `diagrams2/outputs`.



## Mitigations

### AdamNSCL

```bash
cd nscl

# 10-Split CIFAR100
bash scripts_svd/cifar100-10_task_incremental_convnext.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform # AdamNSCL baseline
bash scripts_svd/cifar100-10_task_incremental_convnext.sh --no-backward_transform # AdamNSCL + spectral regularization
bash scripts_svd/cifar100-10_task_incremental_convnext.sh --backward_transform  # AdamNSCL + spectral regularization + backGP

# 20-Split CIFAR100
bash scripts_svd/cifar100-20_task_incremental_convnext.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform # AdamNSCL baseline
bash scripts_svd/cifar100-20_task_incremental_convnext.sh --no-backward_transform # AdamNSCL + spectral regularization
bash scripts_svd/cifar100-20_task_incremental_convnext.sh --backward_transform  # AdamNSCL + spectral regularization + backGP


# 25-Split TinyImageNet
bash scripts/TinyImageNet-25_task_incremental_convnext.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform # AdamNSCL baseline
bash scripts/TinyImageNet-25_task_incremental_convnext.sh --no-backward_transform # AdamNSCL + spectral regularization
bash scripts/TinyImageNet-25_task_incremental_convnext.sh --backward_transform # AdamNSCL + spectral regularization + backGP
```

Outputs can be found in `stdout`. One can use `| tee ...` to determine where to save them.

### GPM

```bash
cd GPMs


# 10-Split CIFAR100; results can be found in GPMs/outputs/convnext_cifar100-10_GPM/
export PREFIX=outputs/convnext_cifar100-10_GPM/log
SUFFIX=baseline bash scripts/cifar100-10_fullGPM_no_keylayers_run.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform
SUFFIX=spectral_reg bash scripts/cifar100-10_fullGPM_no_keylayers_run.sh --no-backward_transform 
SUFFIX=backGP bash scripts/cifar100-10_fullGPM_no_keylayers_run.sh --backward_transform 


# 20-Split CIFAR100; results can be found in GPMs/outputs/convnext_cifar100-20_GPM/
export PREFIX=outputs/convnext_cifar100-20_GPM/log
SUFFIX=baseline bash scripts/cifar100-20_fullGPM_no_keylayers_run.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform
SUFFIX=spectral_reg bash scripts/cifar100-20_fullGPM_no_keylayers_run.sh --no-backward_transform 
SUFFIX=backGP bash scripts/cifar100-20_fullGPM_no_keylayers_run.sh --backward_transform 


# 25-Split TinyImageNet; results can be found in GPMs/outputs/convnext_TinyImageNet_GPM/
export PREFIX=outputs/convnext_TinyImageNet_GPM/log
SUFFIX=baseline bash scripts/TinyImageNet_fullGPM_no_keylayers_run.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform
SUFFIX=spectral_reg bash scripts/TinyImageNet_fullGPM_no_keylayers_run.sh --no-backward_transform 
SUFFIX=backGP bash scripts/TinyImageNet_fullGPM_no_keylayers_run.sh --backward_transform 
```

### SGP

```bash
cd GPMs

# 10-Split CIFAR100; results can be found in GPMs/outputs/convnext_cifar100-10_SGP/ 
export PREFIX=outputs/convnext_cifar100-10_SGP/log
SUFFIX=baseline bash scripts/cifar100-10_fullSGP_no_keylayers_run.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform
SUFFIX=spectral_reg bash scripts/cifar100-10_fullSGP_no_keylayers_run.sh --no-backward_transform 
SUFFIX=backGP bash scripts/cifar100-10_fullSGP_no_keylayers_run.sh --backward_transform 

# 20-Split CIFAR100; results can be found in GPMs/outputs/convnext_cifar100-20_SGP/
export PREFIX=outputs/convnext_cifar100-20_SGP/log
SUFFIX=baseline bash scripts/cifar100-20_fullSGP_no_keylayers_run.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform
SUFFIX=spectral_reg bash scripts/cifar100-20_fullSGP_no_keylayers_run.sh --no-backward_transform 
SUFFIX=backGP bash scripts/cifar100-10_fullSGP_no_keylayers_run.sh --backward_transform --scale_coff 5 --backward_thres 0.40 --gpm_eps 0.60 --gpm_eps_inc 0.02

# 25-Split TinyImageNet; results can be found in GPMs/outputs/convnext_TinyImageNet_SGP/
export PREFIX=outputs/convnext_TinyImageNet_SGP/log
SUFFIX=baseline bash scripts/TinyImageNet_fullSGP_no_keylayers_run.sh --model_weight_decay_type l2 --model_weight_decay 1e-2 --no-backward_transform
SUFFIX=spectral_reg bash scripts/TinyImageNet_fullSGP_no_keylayers_run.sh --no-backward_transform 
SUFFIX=backGP BACKWARD_RATIO=0.75 bash scripts/TinyImageNet_fullSGP_no_keylayers_run.sh --backward_transform 
```

## Experiments for Multi-Step Training and Higher-Order Alignment

See `multi_step/` and `higher_orders/` and `README.md` files under these directories.