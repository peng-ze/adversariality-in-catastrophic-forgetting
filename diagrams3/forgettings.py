from os import environ

environ['http_proxy'] = 'http://172.27.146.92:7890'
environ['https_proxy'] = 'http://172.27.146.92:7890'

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from styles import *
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

def plot_approximated_forgettings(

    project_name,
    backbone,
    lr,
    pass_classifier,
    output_path,
    label_size = 24,
    linewidth = 6,
    tick_size = None,
    legend_size = None,
    element_fontsize = None,
    alignment_value = 1000,
    x_limit_right = 0.8,
    legend=True,
    y_scale=None,
    y_limit=None,
    y_limit_bottom=None,
    query=None,
    allow_inconsistent_steps=False,
    y_tick_count=2,
    cross_modal=False,
):

    if tick_size is None:
        tick_size = label_size * 0.75
    if legend_size is None:
        legend_size = label_size
    if element_fontsize is None:
        element_fontsize = label_size * 0.75

    import comet_ml

    comet_ml.login()
    api = comet_ml.API()

    WORKSPACE_NAME = 'hellway'

    if pass_classifier == True:
        pass_classifier = 'true'
    else:
        pass_classifier = 'false'

    from comet_ml.query import Metric, Parameter

    if query is None:
        backbone_query = Parameter('backbone|name')
        pass_classifier_query = Parameter('classifier|kwargs|pass_classifier')
        lr_query = Parameter('optimizer|kwargs|lr')

        query = (
                (backbone_query == backbone) & (pass_classifier_query == pass_classifier) & (lr_query <= 1.1 * lr) & (lr_query >= 0.9 * lr)
            )

    mixer_experiments = api.query(
        workspace=WORKSPACE_NAME,
        project_name=project_name,
        query=query
    )

    mixer_experiments

    # %%
    from collections import OrderedDict
    from matplotlib.ticker import FuncFormatter, LogLocator


    class MetricPoint:
        def __init__(self, metric_point: dict[str]):
            try:
                self.name: str = metric_point['metricName']    
                self.value = float(metric_point['metricValue'])
                self.step: int = int(metric_point['step']) if metric_point['step'] is not None else None
                self.epoch: int = int(metric_point['epoch']) if metric_point['epoch'] is not None else None
                self.run_context = metric_point['runContext']
                self.timestamp: int = int(metric_point['timestamp'])
                self.offset: int = int(metric_point['offset'])
            except Exception as e:
                assert False, (e, metric_point)
        

    def extract_metrics(
        experiment: comet_ml.APIExperiment,
        metric_names: list[str],
    ):
        res = OrderedDict()
        for name in metric_names:
            res[name] = {'step': [], 'value': []} 
        from requests.exceptions import RequestException
        from time import sleep

        for attempt in range(3):
            try:
                metrics = experiment.get_metrics()
                break
            except RequestException:
                if attempt == 2:
                    raise
                sleep(2)
        for m in metrics:
            m = MetricPoint(m)
            if m.name in metric_names:
                res[m.name]['step'].append(m.step)
                res[m.name]['value'].append(m.value)
    
        return {
            name: {
                'step': np.array(res[name]['step']),
                'value': np.array(res[name]['value'])
            } for name in metric_names
        }

    name_actual_forgetting = 'task_0_actual_forgetting_delta'
    name_random_forgetting = 'task_0_random_frozen_forget_delta'
    name_second_forgetting = 'frozen_approximations_second'
    name_first_forgetting = 'frozen_approximations_first'

    name_alignment = 'task_0_frozen_approximated_alignment'


    metric_names = [
        name_actual_forgetting,
        name_second_forgetting,
        name_first_forgetting,
        name_random_forgetting,
    ]

    all_metrics = OrderedDict()
    for name in metric_names:
        all_metrics[name] = {'step': [], 'value': []}
    for experiment in mixer_experiments:
        metrics_data = extract_metrics(experiment, metric_names)
        for name in all_metrics:
            all_metrics[name]['step'].append(metrics_data[name]['step'])
            all_metrics[name]['value'].append(metrics_data[name]['value'])

    # %%
    for name, dict_tuple in all_metrics.items():
        steps: list[np.ndarray] = dict_tuple['step']
        values: list[np.ndarray] = dict_tuple['value']
        if len(steps[-1]) != len(steps[0]):
            print(steps)
            steps = steps[:-1]
            values = values[:-1]
        if not allow_inconsistent_steps:
            try:
                assert all((s == steps[0]).all() for s in steps), [s.shape for s in steps]
            except:
                assert False,[s.shape for s in steps]

        all_metrics[name]['step'] = steps[0]
        all_metrics[name]['value'] = np.array(values)



    colors = {
        name_actual_forgetting: '#333333',  # Dark gray instead of pure black (easier on eyes)
        name_random_forgetting: orange,     # Warm orange (colorblind safe)
        name_first_forgetting: blue,        # Strong blue (colorblind safe)
        name_second_forgetting: green,      # Blue-green (colorblind safe)
    }

    names = {
        name_actual_forgetting: 'actual',
        name_random_forgetting: 'random',
        name_first_forgetting: '1st-order',
        name_second_forgetting: '2nd-order',
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    max_steps = []
    # Reference line at y=0 with softer styling
    ax.axhline(0, color='#999999', linestyle='--', linewidth=1.5, alpha=0.5, zorder=1)

    for name, dict_tuple in all_metrics.items():
        steps = dict_tuple['step']
        steps = steps - steps[0]
        values = dict_tuple['value']
        values = values - values[:, :1]
        # Plot with higher zorder for curves over reference line
        ax.plot(steps, np.mean(values, axis=0), label=names[name], color=colors[name],
                linewidth=linewidth, zorder=5)
        std = np.std(values, axis=0)
        mean = np.mean(values, axis=0)
        # Slightly more transparent shading for cleaner look
        ax.fill_between(steps, mean - std, mean + std, color=colors[name], alpha=0.15, zorder=2)
        max_steps.append(steps.max())

    ax.set_xlim(right=min(max_steps))
    max_step = min(max_steps)
    ax.set_xlim(left=0, right=max_step)
    ax.set_xticks([0, max_step])
    ax.set_xticklabels(['0', str(int(max_step))])
    ax.get_xticklabels()[-1].set_ha('right')
    # Enhanced tick styling
    if cross_modal:
        y_ticks = np.array([0, 0.05])
        ax.set_ylim(-0.03, 0.05)
    else:
        y_top = y_limit
        if y_top is None:
            y_locator = MaxNLocator(
                nbins=max(1, y_tick_count - 1),
                steps=[1, 2, 2.5, 5, 10],
                min_n_ticks=y_tick_count,
            )
            y_top = y_locator.tick_values(0, ax.get_ylim()[1])[-1]
        y_bottom = -0.1 * y_top
        if y_limit_bottom is not None:
            y_bottom = y_limit_bottom
        y_ticks = np.array([0, y_top])
        ax.set_ylim(y_bottom, y_top)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([
        '0' if abs(value) < 1e-8 else f'{value:g}'
        for value in y_ticks
    ])
    if cross_modal:
        for value, label in zip(y_ticks, ax.get_yticklabels()):
            label.set_rotation_mode('anchor')
            label.set_va('bottom')
            label.set_ha('center' if value == 0 else 'right')
    ax.tick_params(axis='y', labelrotation=90)
    ax.tick_params('both', labelsize=tick_size, width=4.5, length=16, direction='out')

    # Clean axis styling
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(4.5)
    ax.spines['bottom'].set_linewidth(4.5)

    # Light grid background
    ax.grid(True, linestyle='-', linewidth=0.5, color='#E8E8E8', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    if y_scale is not None:
        if isinstance(y_scale, str):
            ax.set_yscale(y_scale)
        else:
            threshold = y_scale if isinstance(y_scale, (int, float)) else 1.0
            forwarded_threshold = 0.8
            def forward(x):
                return forwarded_threshold * x / threshold * (x <= threshold) + (x > threshold) * np.nan_to_num((np.log(x / threshold) + forwarded_threshold), nan=0.0)
            def backward(x):
                return 2 * threshold * x * (x <= forwarded_threshold) + (x > forwarded_threshold) * (threshold * (np.exp(x - forwarded_threshold)))
            ax.set_yscale('function', functions=(forward, backward))

    if legend:
        ax.legend(fontsize=legend_size, frameon=False, loc='best')

    if output_path is not None:
        fig.savefig(output_path, bbox_inches='tight', dpi=300)
        png_path = output_path.replace('.pdf', '.png')
        fig.savefig(png_path, bbox_inches='tight', dpi=300)
    else:
        plt.show()
    plt.close(fig)


def separate_legend(output_path, label_size=24, legend_size=None, linewidth=8):
    if legend_size is None:
        legend_size = label_size


    colors = {
        'actual': '#333333',  # Dark gray (matches plot)
        'random': orange,     # Warm orange
        '1st-order': blue,    # Strong blue
        '2nd-order': green,   # Blue-green
    }

    names = ['actual', 'random', '1st-order', '2nd-order']

    handles = [
        mpatches.Patch(color=colors[name], label=name) 
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(0.01, 0.01))
    ax.axis('off')
    plt.xticks([])
    plt.yticks([])
    legend = ax.legend(
        handles=handles,
        labels=names,
        loc='center',
        fontsize=legend_size,
        frameon=False,
        ncol=len(names),
        handlelength=2.5,
        columnspacing=1.5,
        handletextpad=0.8,
        borderpad=0,
        bbox_to_anchor=(0.5, 0.5),
    )
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
