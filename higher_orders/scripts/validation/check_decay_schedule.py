"""Check the actual SGD decay, epoch boundary, and isolation from new tasks."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.utils.training_budget import apply_old_weight_decay_schedule
from core.utils.utils import OptimizerWithUpdate

for switch in (0, 133):
    weight = torch.nn.Parameter(torch.ones(1, dtype=torch.double))
    optimizer = OptimizerWithUpdate(torch.optim.SGD([weight], lr=.5, weight_decay=.001))
    config = dict(init_epoch=200, dln_old_decay_switch_epoch=switch,
                  dln_old_final_weight_decay=.0001)
    history = []
    for epoch in range(200):
        apply_old_weight_decay_schedule(optimizer, 0, epoch, config)
        history.append(optimizer.param_groups[0]['weight_decay'])
        weight.grad = torch.zeros_like(weight)
        optimizer.optimizer.step()
    expected = [.001]*200 if not switch else [.001]*133 + [.0001]*67
    assert history == expected
    assert math.isclose(weight.item(), math.prod(1-.5*x for x in expected), rel_tol=1e-12)
    new_optimizer = torch.optim.SGD([weight], lr=.1, weight_decay=0)
    apply_old_weight_decay_schedule(new_optimizer, 1, 199, config)
    assert new_optimizer.param_groups[0]['weight_decay'] == 0

print('Fixed/staged SGD decay, 133/67 boundary, zero new-task decay: pass')
