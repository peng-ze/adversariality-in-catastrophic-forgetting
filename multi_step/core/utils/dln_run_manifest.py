"""Do not silently reuse a completed experiment with different parameters."""
import hashlib
import json
from pathlib import Path
import torch


def prepare_dln_run(config):
    # These target controls are implemented by PreparedMNIST; reject a silent
    # fallback to an unmodified task when the prepared cache is missing.
    if (config.get('dln_nn_rank',0) or config.get('dln_channel_scales','')) and not config.get('dln_data_cache'):
        raise ValueError('DLN NN/channel spectrum controls require dln_data_cache')
    directory = Path(config['dln_output'])
    directory.mkdir(parents=True, exist_ok=True)
    # Device and presentation settings do not change the experimental protocol.
    ignored = {'device_ids', 'dln_output', 'dump_path', 'local_log_dir',
               'experiment_name', 'project_name', 'workspace_name', 'comment'}
    parameters = {k: v for k, v in config.items() if k not in ignored}
    if parameters.get('dln_principal_rotation_angle', 0.) == 0. and parameters.get('dln_selected_spectrum_scale', 1.) == 1.:
        for key in ['dln_principal_rotation_angle', 'dln_selected_spectrum_scale', 'dln_principal_partner']:
            parameters.pop(key, None)
    parameters = json.loads(json.dumps(parameters, default=lambda x: x.tolist() if isinstance(x, torch.Tensor) else str(x)))
    sources = {}
    paths = []
    if config.get('dln_data_cache'):
        paths.append(Path(config['dln_data_cache']) / 'preparation.json')
    if config.get('dln_old_checkpoint'):
        paths.append(Path(config['dln_old_checkpoint']))
    for path in paths:
        with path.open('rb') as handle:
            sources[str(path)] = hashlib.file_digest(handle, 'sha256').hexdigest()
    manifest = dict(parameters=parameters, sources=sources)
    path = directory / 'run_manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f'Experiment configuration or source changed: use a new output directory ({directory})')
    else:
        if (directory / 'done.json').exists():
            raise ValueError(f'Completed run has no configuration manifest: preserve it and use a new directory ({directory})')
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    if (directory / 'done.json').exists():
        print(f'Skipping completed run with matching configuration: {directory}')
        return False
    return True
