"""Small local replacement for the Comet methods used by the original trainer."""
import json
import re
from pathlib import Path


class LocalExperiment:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.curr_step = 0
        self._file = (self.directory / 'events.jsonl').open('a', buffering=1)

    @staticmethod
    def _convert(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu()
        if hasattr(value, 'tolist'):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        return repr(value)

    def _write(self, kind, **values):
        self._file.write(json.dumps(dict(kind=kind, **values), default=self._convert) + '\n')

    def set_step(self, step):
        self.curr_step = int(step)

    def set_name(self, name):
        self._write('name', name=name)

    def log_parameter(self, name, value):
        self.log_parameters({name: value})

    def log_parameters(self, values, **kwargs):
        self._write('parameters', values=values, **kwargs)

    def log_metric(self, name, value, **kwargs):
        self.log_metrics({name: value}, **kwargs)

    def log_metrics(self, values, step=None, prefix=None, **kwargs):
        # Keep explicit zeros and prefixes; they distinguish paired task curves.
        self._write('metrics', values=values, step=self.curr_step if step is None else step,
                    prefix=prefix, **kwargs)

    def log_curve(self, name, x, y, **kwargs):
        self._write('curve', name=name, x=x, y=y, **kwargs)

    def log_image(self, image_data, name='image', step=None, **kwargs):
        from matplotlib import pyplot as plt
        step = self.curr_step if step is None else step
        path = self.directory / (re.sub(r'[^\w.-]+', '_', name) + f'_{step}.png')
        if hasattr(image_data, 'savefig'):
            image_data.savefig(path)
        else:
            image = image_data.detach().cpu().numpy() if hasattr(image_data, 'detach') else image_data
            if kwargs.get('image_channels') == 'first' and getattr(image, 'ndim', 0) == 3:
                image = image.transpose(1, 2, 0)
            plt.imsave(path, image)
        self._write('image', name=name, path=path, step=step)

    def flush(self, **kwargs):
        self._file.flush()
