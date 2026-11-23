import torch
from matplotlib import pyplot as plt
import matplotlib.patches as mpatches
import os
import numpy as np
from os import path
from cdf_generate import cdf_generate
from styles import *

_color_actual = dark_blue    # Deep blue for actual alignment (primary data)
_color_random = orange       # Warm orange for random baseline (contrast)

def plot_alignment(
    data_root, 
    output_path,
    step = 0,
    alignment_with = 'grad',
    x_axis_name = 'Eigenvalue',
    y_axis_name = 'Projection CDF',
    has_x_label = True,
    has_y_label = True,
    compared_points = [0.01,0.05],
    spectrum_mark_pos = ['right', 'right'],
    linewidth = 5,
    label_size = 20,
    tick_size = None,
    legend_size = None,
    element_fontsize = None,
    alignment_value = None,
    x_limit_right = None,
    x_limit_left = None,
    actual_color=None,
    random_color="#aaaaaa",
):
    color_random = random_color
    color_actual = actual_color if actual_color is not None else _color_actual
    if tick_size is None:
        tick_size = label_size * 0.75
    if legend_size is None:
        legend_size = label_size
    if element_fontsize is None:
        element_fontsize = label_size * 0.75

    if spectrum_mark_pos is None:
        spectrum_mark_pos = [None] * len(compared_points)

    alignment_eigenvalues: torch.Tensor = torch.load(path.join(
        data_root,
        f'Projection_task1_{step}_{alignment_with}_eigenvalues.pth',
    ), weights_only=False)
    alignment_weights: torch.Tensor = torch.load(path.join(
        data_root,
        f'Projection_task1_{step}_{alignment_with}_weights.pth'
    ), weights_only=False)


    task0_step = None
    for dir in os.listdir(data_root):
        if dir.startswith('HessianSpectrum_task0_') and dir.endswith('_eigenvalues.pth'):
            assert task0_step is None
            task0_step = int(dir.split('_')[2])



    spectrum_eigenvalues: torch.Tensor = torch.load(path.join(
        data_root,
        f'HessianSpectrum_task0_{task0_step}_eigenvalues.pth'
    ), weights_only=False)

    spectrum_weights: torch.Tensor = torch.load(path.join(
        data_root,
        f'HessianSpectrum_task0_{task0_step}_weights.pth'
    ), weights_only=False)
    alignment_dict =  torch.load(path.join(
        data_root,
        'scalar_alignment.pth'
    ))
    if alignment_value is None:
        alignment_steps: torch.Tensor = alignment_dict['steps']
        alignment_values: torch.Tensor = alignment_dict['alignment']
        assert alignment_steps[0] == alignment_steps.min()
        alignment_value = alignment_values[0]


    alignment_cdf, alignment_x = cdf_generate(alignment_eigenvalues, alignment_weights, num_bins=5000)
    spectrum_cdf, spectrum_x = cdf_generate(spectrum_eigenvalues, spectrum_weights, num_bins=5000)

    plt.gcf().set_size_inches(6,6)



    plt.plot(spectrum_x, spectrum_cdf, label='random', color=color_random, linewidth=linewidth)
    plt.plot(alignment_x, alignment_cdf, label='actual', color=color_actual, linewidth=linewidth)

    plt.ylim(bottom=-0.1)
    if x_limit_right is not None:
        x_limit_right = min(x_limit_right, max(spectrum_x.max(), alignment_x.max()))
        plt.xlim(right=x_limit_right)
    if x_limit_left is None:
        plt.xlim(left=min(spectrum_x.min(), alignment_x.min()) * 1.2)
    else:
        x_limit_left = max(x_limit_left, min(spectrum_x.min(), alignment_x.min()))
        plt.xlim(left=x_limit_left)

    x_limit_right = plt.xlim()[1]

    def mark_comparison(ratio: float, height: float, spectrum_mark_pos: str=None):
        # 找到 alignment_cdf 中最后一处大于等于 ratio 的 x
        idx = (alignment_cdf >= ratio).nonzero()[0]
        if len(idx) > 0:
            last_idx = idx[-1]
            x_value = alignment_x[last_idx]
            if x_value > x_limit_right:
                return
            # plt.text(x_value, ratio, f'{x_value:.2f}', color='r', va='bottom', ha='right')
            alignment_val = alignment_cdf[last_idx]
            height = max(height, alignment_val + 0.1)
            # 在 spectrum_x 中找到最接近 x_value 的索引
            spectrum_idx = (np.abs(spectrum_x - x_value)).argmin()
            spectrum_val = spectrum_cdf[spectrum_idx]
            plt.axvline(x_value, linestyle='--', alpha=0.4, color='#666666', ymin=-0.1, ymax=height, linewidth=linewidth / 1.5)
            plt.scatter(x_value, alignment_val, color=color_actual, s=linewidth * 30, edgecolors='white', linewidths=1.5, zorder=10)
            plt.scatter(x_value, spectrum_val, color=color_random, s=linewidth * 30, edgecolors='white', linewidths=1.5, zorder=10)

            text_shift_y = 0.015
            text_shift_pt = ylength_to_pt(plt, text_shift_y)
            text_shift_x = pt_to_xlength(plt, text_shift_pt)
        
            # plt.text(x_value + text_shift_x, alignment_val + text_shift_y, f'{alignment_val * 100:.0f}%', color=color_actual, va='bottom', ha='left', fontsize=element_fontsize)
            # if spectrum_mark_pos == 'left':
                # plt.text(x_value - text_shift_x, -text_shift_y, f'{spectrum_val * 100:.1f}%', color=color_random, va='top', ha='right', fontsize=element_fontsize)
            # elif spectrum_mark_pos == 'right' or spectrum_mark_pos is None:
                # plt.text(x_value + text_shift_x, -text_shift_y, f'{spectrum_val * 100:.1f}%', color=color_random, va='top', ha='left', fontsize=element_fontsize)
            plt.text(x_value + text_shift_x, height, f'{alignment_val * 100:.0f}% vs {spectrum_val * 100:.1g}%', color=color_random, va='top', ha='left', fontsize=element_fontsize)
            plt.text(x_value + text_shift_x, height, f'{alignment_val * 100:.0f}% vs', color='black', va='top', ha='left', fontsize=element_fontsize)
            plt.text(x_value + text_shift_x, height, f'{alignment_val * 100:.0f}% ', color=color_actual, va='top', ha='left', fontsize=element_fontsize)


    for i, c in enumerate(sorted(compared_points, reverse=True)):
        mark_comparison(c, 0.4 * 0.5 ** i)

    if alignment_value is not None:
        alignment_value_pos_x = plt.gca().get_xlim()[-1] - pt_to_xlength(plt, ylength_to_pt(plt, 0.05))
        plt.text(alignment_value_pos_x, 0.88, f'α={alignment_value:.0f}', va='top', ha='right', fontsize=label_size * 0.9, color=color_actual)


    # plt.xlabel(x_axis_name, **({'color': 'white'} if not has_x_label else {}), fontsize=label_size)
    # plt.ylabel(y_axis_name, **({'color': 'white'} if not has_y_label else {}), fontsize=label_size)

    # Enhanced tick and spine styling
    ax = plt.gca()
    ax.tick_params(axis='both', labelsize=tick_size, width=3, length=16, direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(3)
    ax.spines['bottom'].set_linewidth(3)

    # Light grid background
    ax.grid(True, linestyle='-', linewidth=0.5, color='#E8E8E8', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.locator_params(axis='both', nbins=4)
    ax.tick_params(axis='y', labelrotation=90)

    # plt.legend(fontsize=legend_size)
    if output_path is not None:
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        png_path = output_path.replace('.pdf', '.png')
        plt.savefig(png_path, bbox_inches='tight', dpi=300)
    plt.close()



def separate_legend(output_path: str):
    fig, ax = plt.subplots(figsize=(0.01, 0.01))
    ax.axis('off')
    plt.xticks([])
    plt.yticks([])
    handles = [
        mpatches.Patch(color=_color_random, label='random'),
        mpatches.Patch(color=_color_actual, label='actual'),
    ]
    legend = ax.legend(handles=handles, loc='center', ncol=len(handles), frameon=False, fontsize=32)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close()
