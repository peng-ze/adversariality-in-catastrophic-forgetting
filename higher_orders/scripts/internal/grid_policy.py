"""Optional decay policy chosen after the L=12, r=2 paired pilot.

Use fixed 1e-3 for r=2 and L>=12; retain 133/67 staged decay elsewhere.
Keep the two output roots separate so prior runs are never overwritten.
"""
from pathlib import Path
import math


def fixed_deep_case(L, r):
    return L >= 12 and r == 2


def case_root(root, L, r, deep_r2_fixed_root=None):
    return Path(deep_r2_fixed_root if deep_r2_fixed_root is not None
                and fixed_deep_case(L, r) else root)


def validate_policy(protocol, L, r):
    switch = 0 if fixed_deep_case(L, r) else 133
    if (not math.isclose(float(protocol['--optimizer.kwargs.init-weight-decay']), .001)
            or int(protocol.get('--dln-old-decay-switch-epoch', 0)) != switch
            or (switch and not math.isclose(
                float(protocol['--dln-old-final-weight-decay']), .0001))):
        raise ValueError(f'Decay schedule disagrees with selected policy at L={L}, r={r}')
