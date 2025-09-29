from os import environ

environ['http_proxy'] = 'http://114.212.81.77:808'
environ['https_proxy'] = 'http://114.212.81.77:808'

from matplotlib import pyplot as plt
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
    allow_inconsistent_steps=False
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
        metrics = experiment.get_metrics()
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
        name_actual_forgetting: 'black',
        name_random_forgetting: orange,
        name_first_forgetting: blue,
        name_second_forgetting: green,
    }

    names = {
        name_actual_forgetting: 'actual',
        name_random_forgetting: 'random',
        name_first_forgetting: '1st-order',
        name_second_forgetting: '2nd-order',
    }

    plt.figure(figsize=(6,4))
    max_steps = []
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    for name, dict_tuple in all_metrics.items():
        steps = dict_tuple['step']
        steps = steps - steps[0]
        values = dict_tuple['value']
        values = values - values[:, :1]
        plt.plot(steps, np.mean(values, axis=0), label=names[name], color=colors[name], linewidth=linewidth) 
        std = np.std(values, axis=0)
        mean = np.mean(values, axis=0)
        plt.fill_between(steps, mean - std, mean + std, color=colors[name], alpha=0.2)
        max_steps.append(steps.max())

    plt.xlim(right=min(max_steps))
    if y_limit is not None:
        plt.ylim(top=y_limit)
    if y_limit_bottom is not None:
        plt.ylim(bottom=y_limit_bottom)
    plt.tick_params('both', labelsize=tick_size)
    if y_scale is not None:
        if isinstance(y_scale, str):
            plt.yscale(y_scale)
        else:
            threshold = y_scale if isinstance(y_scale, (int, float)) else 1.0
            forwarded_threshold = 0.8
            def forward(x):
                return forwarded_threshold * x / threshold * (x <= threshold) + (x > threshold) * np.nan_to_num((np.log(x / threshold) + forwarded_threshold), nan=0.0)
            def backward(x):
                return 2 * threshold * x * (x <= forwarded_threshold) + (x > forwarded_threshold) * (threshold * (np.exp(x - forwarded_threshold)))
            plt.yscale('function', functions=(forward, backward))

    


    if legend:
        plt.legend(fontsize=legend_size)
    if output_path is not None:
        plt.savefig(output_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def separate_legend(output_path, label_size=24, legend_size=None, linewidth=8):
    if legend_size is None:
        legend_size = label_size


    colors = {
        'actual': 'black',
        'random': orange,
        '1st-order': blue,
        '2nd-order': green,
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