"""Check coverage, training protocol and finite measurements before grid expansion."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.internal.run_state import completed
from scripts.internal.grid_policy import case_root, validate_policy


def audit(root, depths, seeds, old_weight_decay=1e-4, uniform_phi=None, deep_r2_fixed_root=None):
    report = dict(complete=[], incomplete=[], missing=[], invalid=[])
    hashes = {}
    for L,r,seed in itertools.product(depths, (2,4,6,8,10), seeds):
        name = f'D{L}_r{r}_s{seed}'
        directory = case_root(root, L, r, deep_r2_fixed_root)/'new'/name/'expected1_n11100'
        if not directory.exists():
            report['missing'].append(name)
            continue
        if not (directory/'done.json').exists():
            report['incomplete'].append(name)
            continue
        try:
            protocol = json.loads((directory/'higher_orders_protocol.json').read_text())
            if deep_r2_fixed_root is not None:
                validate_policy(protocol, L, r)
            if not math.isclose(float(protocol['--optimizer.kwargs.init-weight-decay']), old_weight_decay, rel_tol=1e-6):
                raise ValueError('Old weight decay differs from the requested grid')
            values = completed(directory, protocol)
            if uniform_phi is not None and bool(values.get('uniform_phi', False)) != uniform_phi:
                raise ValueError('Phi whitening differs from the requested grid')
            if values['trace_samples'] != 512 or values['new_task_samples'] != 512:
                raise ValueError('Both sampling counts must be 512')
            if values['depth'] != L or values['configured_rank'] != r:
                raise ValueError('Depth/rank disagrees with grid')
            if int(protocol['--classifier.kwargs.p-max']) != 12:
                raise ValueError('Expected p_max=12')
            # Hash tensors, not the serialization archive (which includes seed metadata).
            import torch
            weights = torch.load(directory/'old_checkpoint.pt', map_location='cpu', weights_only=False)['weights']
            digest = hashlib.sha256()
            for weight in weights:
                digest.update(weight.numpy().tobytes())
            fingerprint = digest.hexdigest()
            if fingerprint in hashes:
                raise ValueError(f'Old weights identical to {hashes[fingerprint]}')
            hashes[fingerprint] = name
            report['complete'].append(dict(name=name, source=str(directory), weight_sha256=fingerprint,
                uniform_phi=bool(values.get('uniform_phi',False)),
                max_layer_tail_energy=values['max_layer_tail_energy'],
                layer_energy_over_ideal=values['layer_energy_over_ideal']*(values['rank']/r)**(1-1/L),
                target_singular_cv=values['target_singular_cv'],
                product_target_relative_error=values['product_target_relative_error']))
        except (ValueError, KeyError, OSError) as error:
            report['invalid'].append(dict(name=name, error=str(error)))
    report['ready_for_review'] = not any(report[key] for key in ('missing','incomplete','invalid'))
    if deep_r2_fixed_root is not None:
        report['decay_policy'] = dict(staged_root=str(root), fixed_root=str(deep_r2_fixed_root),
            fixed_region='L>=12 and r=2; fixed 1e-3; all other cases use 133/67 staged decay')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--depths', type=int, nargs='+', default=list(range(2,9)))
    parser.add_argument('--seeds', type=int, nargs='+', default=[1,2,3])
    parser.add_argument('--old-weight-decay', type=float, default=1e-4)
    parser.add_argument('--uniform-phi', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--deep-r2-fixed-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.depths, args.seeds, args.old_weight_decay, args.uniform_phi,
                   args.deep_r2_fixed_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key:len(report[key]) for key in ('complete','incomplete','missing','invalid')}))
    raise SystemExit(0 if report['ready_for_review'] else 1)
