"""Claim a fresh run or validate a completed run before skipping it.

An incomplete directory requires inspection; it is never silently overwritten.
Shard-specific expanded config filenames are ignored, but their contents match.
"""
import json
import hashlib
import math
import sys
from pathlib import Path


def normalized_protocol(protocol):
    """Allow adding sample archives to an otherwise identical completed run."""
    import yaml
    result=dict(protocol)
    result.pop('--classifier.kwargs.measurement-dir',None)
    config=yaml.safe_load(result['expanded_config'])
    config['classifier']['kwargs'].pop('measurement_dir',None)
    result['expanded_config']=config
    return result


def completed(directory, protocol):
    import torch
    parameters = json.loads((directory/'run_manifest.json').read_text())['parameters']
    optimizer = parameters['optimizer']['kwargs']
    uniform_phi = protocol.get('--tasks.mnist.uniform-phi', 'false') == 'true'
    if bool(parameters['tasks']['mnist'].get('uniform_phi', False)) != uniform_phi:
        raise ValueError(f'Phi whitening differs from the requested protocol: {directory}')
    if parameters.get('dln_data_cache') or not parameters.get('inc_random_rotate'):
        raise ValueError(f'Require original data pipeline with new-task rotation: {directory}')
    if (parameters['init_epoch'] != 200 or
            optimizer['init_weight_decay'] != float(protocol['--optimizer.kwargs.init-weight-decay']) or
            optimizer['inc_weight_decay'] != 0 or parameters.get('dln_old_checkpoint')):
        raise ValueError(f'Actual training settings disagree with protocol: {directory}')
    done = json.loads((directory/'done.json').read_text())
    if not done['complete'] or done['task'] != 1 or done.get('old_checkpoint'):
        raise ValueError(f'Not a completed fresh-old two-task run: {directory}')
    checkpoint = torch.load(directory/'old_checkpoint.pt', map_location='cpu', weights_only=False)
    if checkpoint['old_epochs'] != 200 or checkpoint['seed'] != int(protocol['--seed']):
        raise ValueError(f'Wrong old training duration/seed: {directory}')
    switch = int(protocol.get('--dln-old-decay-switch-epoch', 0))
    final_decay = float(protocol.get('--dln-old-final-weight-decay', 0.0001))
    if (int(parameters.get('dln_old_decay_switch_epoch', 0)) != switch or
            (switch and float(parameters['dln_old_final_weight_decay']) != final_decay)):
        raise ValueError('Actual weight decay schedule disagrees with protocol')
    history = checkpoint.get('weight_decay_history')
    if switch or history is not None:
        if history is None or len(history) != 200:
            raise ValueError('Missing complete old-task weight decay history')
        for epoch, groups in enumerate(history):
            expected = final_decay if switch and epoch >= switch else optimizer['init_weight_decay']
            if not groups or any(not math.isclose(value, expected, rel_tol=1e-9) for value in groups):
                raise ValueError(f'Wrong applied decay at old epoch {epoch+1}')
    depth = int(2*float(protocol['--backbone.kwargs.depth'])+2)
    if len(checkpoint['weights']) != depth or checkpoint['old_steps'] != 23600:
        raise ValueError(f'Wrong old depth/step count: {directory}')
    mode = int(protocol['--classifier.kwargs.average-new-tasks'])
    prefix = 'expected_new_task' if mode else 'concrete_new_task'
    events = [json.loads(line) for line in (directory/'local/events.jsonl').read_text().splitlines()]
    metrics = [event['values'] for event in events if event.get('prefix','').endswith('/'+prefix)]
    if len(metrics) != 1:
        raise ValueError(f'Expected one diagnostic: {directory}')
    values = metrics[0]
    if not values.get('original_whitener'):
        raise ValueError(f'Diagnostic did not use the original Whitener: {directory}')
    if bool(values.get('uniform_phi', False)) != uniform_phi:
        raise ValueError('Measured Phi whitening differs from training configuration')
    if uniform_phi:
        singular = torch.linalg.svdvals(checkpoint['phi'].double())
        rank = int(parameters['tasks']['mnist']['rank'])
        if (float(singular[:rank].std(unbiased=False)/singular[:rank].mean()) > 1e-5 or
                float(singular[rank:].square().sum()/singular.square().sum()) > 1e-10):
            raise ValueError('Checkpoint Phi does not have an equal nonzero rank-r spectrum')
    if values['new_task_samples'] != (int(protocol['--classifier.kwargs.new-task-samples']) if mode else 1):
        raise ValueError('Wrong new-task sample count')
    if values['trace_samples'] != int(protocol['--classifier.kwargs.trace-max-steps']):
        raise ValueError('Wrong trace sample count')
    record=torch.load(directory/'measurements/task_1.pt',map_location='cpu',weights_only=False)
    digest=hashlib.sha256()
    for weight in checkpoint['weights']:
        value=weight.contiguous()
        digest.update(str((tuple(value.shape),str(value.dtype))).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    if digest.hexdigest()!=record['metadata']['weight_sha256']:
        raise ValueError('Archived measurement belongs to different old weights')
    target=checkpoint['phi'].contiguous()
    digest=hashlib.sha256()
    digest.update(str((tuple(target.shape),str(target.dtype))).encode())
    digest.update(target.view(torch.uint8).numpy().tobytes())
    if digest.hexdigest()!=record['metadata']['target_sha256']:
        raise ValueError('Archived measurement belongs to a different old target')
    if bool(record['metadata']['source'].get('uniform_phi', False)) != uniform_phi:
        raise ValueError('Raw measurement has a different Phi whitening setting')
    if record['new_task_forms'].shape[0]!=values['new_task_samples'] or record['sphere_forms'].shape[0]!=values['trace_samples']:
        raise ValueError('Incomplete raw sample archive')
    for p in range(2, min(2*depth, int(protocol['--classifier.kwargs.p-max']))+1, 2):
        for key in ('alignment', 'numerator', 'gaussian_trace', 'norm_moment'):
            if not math.isfinite(values[f'order_{p}_{key}']):
                raise ValueError(f'Nonfinite p={p} {key}: {directory}')
        archived=record['measurements'][p]['alignment']
        reconstructed=float(record['new_task_forms'][:,p].mean()/(
            record['sphere_forms'][:,p].mean()*record['gradient_squared_norms'].pow(p/2).mean()))
        if not math.isfinite(archived) or not math.isclose(archived,reconstructed,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError(f'Cannot reconstruct per-weight alignment at p={p}')
    return values


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    args = sys.argv[3:]
    if len(args) % 2:
        raise ValueError('Run arguments must be --key value pairs')
    protocol = dict(zip(args[::2], args[1::2]))
    config = Path(protocol.pop('--config'))
    protocol['expanded_config'] = config.read_text()
    if (int(protocol['--init-epoch']) != 200 or
            float(protocol['--optimizer.kwargs.init-weight-decay']) <= 0 or
            float(protocol['--optimizer.kwargs.inc-weight-decay']) != 0 or
            '--dln-old-checkpoint' in protocol or protocol.get('--dln-data-cache') or
            protocol.get('--inc-random-rotate') != 'true' or
            protocol.get('--dln-uniform-phi', '0') != '0'):
        raise ValueError('Require original data pipeline, fresh 200-epoch old training, positive old decay and zero new decay')
    path = directory/'higher_orders_protocol.json'
    if directory.exists():
        if not path.exists() or normalized_protocol(json.loads(path.read_text())) != normalized_protocol(protocol):
            raise ValueError(f'Existing run has a different or missing protocol: {directory}')
        completed(directory, protocol)
        print('complete')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(protocol, indent=2))
        print('fresh')
