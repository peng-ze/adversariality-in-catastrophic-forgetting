"""
Generate scalar alignment plots over training steps.
Uses line plot with shaded regions (quartiles) instead of box plots.
Optimized for presentation with large fonts.
"""
import sys
sys.path.insert(0, '/data/zj/Nature/diagrams_my')
from styles import *
import torch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def load_alignment_data(data_roots):
    """Load scalar alignment data from multiple experimental runs."""
    all_alignments = []
    all_steps = []

    for root in data_roots:
        alignment_path = Path(root) / 'scalar_alignment.pth'
        if alignment_path.exists():
            data = torch.load(alignment_path, map_location='cpu', weights_only=False)
            all_steps.append(data['steps'].numpy())
            all_alignments.append(data['alignment'].numpy())

    if len(all_steps) == 0:
        return None, None

    # Use all available points for denser visualization
    min_len = min(len(s) for s in all_steps)

    # Truncate all arrays to consistent length (use all points)
    steps = all_steps[0][:min_len]
    all_alignments = np.array([a[:min_len] for a in all_alignments])

    return steps, all_alignments


def generate_data_roots(prefix, n_runs=5):
    """Generate list of experiment directories."""
    return [f"{prefix}_{i}" for i in range(1, n_runs + 1)]


def plot_scalar_alignment(
    data_prefix,
    output_path,
    arch_label='Architecture',
    color=blue,
    n_runs=5,
    label_size=24,
    linewidth=6,
    figsize=(8, 6),
    y_limit=None,
    show_outliers=True,
):
    """
    Plot scalar alignment over training with line + shaded quartile region.

    Args:
        data_prefix: Path prefix for experiment data
        output_path: Where to save the plot
        arch_label: Architecture name for title/legend
        color: Line color
        n_runs: Number of experimental runs
        label_size: Font size for labels
        linewidth: Line width
        figsize: Figure size
        y_limit: Y-axis upper limit
        show_outliers: Whether to show individual run lines as thin lines
    """
    # Load data
    data_roots = generate_data_roots(data_prefix, n_runs=n_runs)
    steps, alphas = load_alignment_data(data_roots)

    if steps is None:
        print(f"⚠️  No data found for {data_prefix}")
        return

    # Convert to relative steps
    new_task_steps = steps - steps[0]

    # Calculate statistics
    mean_alpha = np.mean(alphas, axis=0)
    q25 = np.percentile(alphas, 25, axis=0)
    q75 = np.percentile(alphas, 75, axis=0)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Plot individual runs as thin lines (optional)
    if show_outliers:
        for i in range(alphas.shape[0]):
            ax.plot(new_task_steps, alphas[i, :], color=color,
                   alpha=0.15, linewidth=linewidth * 0.3, zorder=1)

    # Plot mean line (bold)
    ax.plot(new_task_steps, mean_alpha, color=color, linewidth=linewidth,
            label=arch_label, zorder=5)

    # Plot shaded quartile region
    ax.fill_between(new_task_steps, q25, q75, color=color, alpha=0.2, zorder=2)

    # Add markers at data points for clarity
    ax.scatter(new_task_steps, mean_alpha, color=color, s=linewidth * 35,
              edgecolors='white', linewidths=2.5, zorder=10)

    # Formatting
    tick_size = label_size * 0.88
    ax.set_xlim(-2, max(new_task_steps) + 2)

    if y_limit is not None:
        ax.set_ylim(0, y_limit)
    else:
        # Auto-scale with some headroom
        ax.set_ylim(0, np.max(alphas) * 1.15)

    # Enhanced styling
    ax.tick_params(axis='y', labelrotation=90)
    ax.tick_params(axis='both', labelsize=tick_size, width=3, length=16, direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(3)
    ax.spines['bottom'].set_linewidth(3)
    ax.grid(False)

    # Legend
    # ax.legend(fontsize=label_size * 0.9, frameon=False, loc='best')

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"✓ Saved: {output_path}")


def plot_multiple_alignments_box(
    configs,
    output_path,
    label_size=24,
    linewidth=6,
    figsize=(10, 6),
    y_limit=None,
    y_ticks=None,
    x_ticks=None,
    connect_medians=True,
    offset_boxes=True,
):
    """
    Plot multiple scalar alignments using box plots on the same figure.

    Args:
        configs: List of dicts with 'prefix', 'label', 'color', 'n_runs'
        output_path: Where to save the plot
        label_size: Font size for labels
        linewidth: Line width for box edges
        figsize: Figure size
        y_limit: Y-axis upper limit
        connect_medians: Whether to connect median points with lines
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Load all data first to determine x positions
    all_data = []
    for config in configs:
        data_roots = generate_data_roots(config['prefix'], n_runs=config.get('n_runs', 5))
        steps, alphas = load_alignment_data(data_roots)

        if steps is None:
            print(f"⚠️  No data found for {config['prefix']}")
            continue

        new_task_steps = steps - min(steps)
        all_data.append({
            'steps': new_task_steps,
            'alphas': alphas,
            'color': config['color'],
            'label': config['label']
        })

    if len(all_data) == 0:
        print("⚠️  No data to plot")
        return

    # Ensure all data have the same number of time points
    min_points = min(len(d['steps']) for d in all_data)
    for data in all_data:
        data['steps'] = data['steps'][:min_points]
        data['alphas'] = data['alphas'][:, :min_points]

    # Box plot parameters - adaptive width based on step spacing
    n_steps = len(all_data[0]['steps'])
    n_configs = len(all_data)
    step_spacing = np.min(np.diff(all_data[0]['steps'])) if n_steps > 1 else 20
    box_width = step_spacing * 0.10
    # Anchor the first architecture and separate subsequent boxes to the right.
    total_width = n_configs * box_width * 1.15  # slight gap
    offsets = np.zeros(n_configs)
    if offset_boxes:
        offsets = np.linspace(0, total_width - box_width, n_configs) * 1.44

    # Enable grid first (background layer, zorder=0)
    ax.grid(True, linestyle='-', linewidth=0.5, color='#E8E8E8', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    # First pass: Draw connecting lines with offset (zorder=2)
    if connect_medians:
        for config_idx, data in enumerate(all_data):
            steps = data['steps']
            alphas = data['alphas']
            color = data['color']

            pos = steps + offsets[config_idx]
            medians = [np.median(alphas[:, i]) for i in range(n_steps)]
            ax.plot(pos, medians, color=color, linewidth=3,
                   linestyle='-', alpha=0.9, zorder=2)

    # Second pass: Draw box plots with same offset (zorder=5, on top)
    for config_idx, data in enumerate(all_data):
        steps = data['steps']
        alphas = data['alphas']
        color = data['color']
        label = data['label']

        box_positions = steps + offsets[config_idx]

        box_data = [alphas[:, i] for i in range(n_steps)]

        bp = ax.boxplot(
            box_data,
            positions=box_positions,
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(linewidth=0, zorder=6),
            whiskerprops=dict(linewidth=2.5, color=color, zorder=5),
            capprops=dict(linewidth=7, color=color, zorder=5),
            boxprops=dict(linewidth=7, zorder=5)
        )

        for patch in bp['boxes']:
            patch.set_facecolor(color)
            patch.set_alpha(1.0)
            patch.set_edgecolor(color)
            patch.set_zorder(5)

        # Circular markers at median (same offset)
        medians = [np.median(alphas[:, i]) for i in range(n_steps)]
        ax.scatter(box_positions, medians, color='white', s=90,
                  edgecolors=color, linewidths=2.5, zorder=7)

        ax.plot([], [], color=color, linewidth=8, label=label, alpha=0.7)

    # Formatting
    tick_size = label_size * 0.88

    tick_steps = np.arange(0, all_data[0]['steps'][-1] + 1, 20)
    ax.set_xticks(tick_steps)
    ax.locator_params(axis='y', nbins=2)
    labeled_ticks = tick_steps if x_ticks is None else x_ticks
    ax.set_xticklabels([
        str(int(tick)) if tick in labeled_ticks else ''
        for tick in tick_steps
    ])
    # Leave some space on the left of x=0
    steps_range = all_data[0]['steps']
    right_padding = max(3, offsets.max() + box_width / 2 + 2)
    ax.set_xlim(steps_range[0] - 8, steps_range[-1] + right_padding)

    if y_limit is not None:
        ax.set_ylim(0, y_limit)
    if y_ticks is not None:
        ax.set_yticks(y_ticks)

    # Enhanced styling
    ax.tick_params(axis='y', labelrotation=90)
    ax.tick_params(axis='both', labelsize=tick_size, width=3, length=16, direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(3)
    ax.spines['bottom'].set_linewidth(3)
    # Grid already enabled above

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', dpi=300)
    # Also save PNG
    png_path = output_path.replace('.pdf', '.png')
    fig.savefig(png_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"✓ Saved: {output_path} + {png_path}")


def main():
    """Generate all scalar alignment plots."""
    print("="*60)
    print("Generating Scalar Alignment Plots (Line + Shaded)")
    print("="*60)

    output_dir = Path('outputs/main3/alignments')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir2 = Path('outputs/main3/alignments')

    # Presentation-friendly settings
    label_size = 48
    linewidth = 6

    # Base path for CV experiments
    base_path = '/home/pz/hellway/libcontinual/output/cv'

    configs = [
        {
            'name': 'resnet18',
            'prefix': f'{base_path}/resnet18/lr1e-3_PassClassifier_false',
            'label': 'ResNet-18',
            'color': '#619ac5',
            'y_limit': 16000,
        },
        {
            'name': 'vit_small',
            'prefix': f'{base_path}/vit_small/lr1e-2_PassClassifier_false',
            'label': 'ViT-Small',
            'color': '#6bb99f',
            'y_limit': 20000,
        },
        {
            'name': 'mixer',
            'prefix': f'{base_path}/mixer/lr1e-2_PassClassifier_false',
            'label': 'MLP-Mixer',
            'color': '#e5be60',
            'y_limit': 12000,
        },
    ]

    for config in configs:
        print(f"\n→ Plotting {config['label']}...")
        plot_scalar_alignment(
            data_prefix=config['prefix'],
            output_path=str(output_dir / f"{config['name']}.pdf"),
            arch_label=config['label'],
            color=config['color'],
            label_size=label_size,
            linewidth=linewidth,
            y_limit=config['y_limit'],
            show_outliers=True,
        )

    # Cross-modal experiments
    base_path_cvnlp = '/home/pz/hellway/libcontinual/output/cvnlp'

    cvnlp_configs = [
        {
            'name': 'cv_nlp_mixer',
            'prefix': f'{base_path_cvnlp}/mixer/lr1e-3_PassClassifier_false',
            'label': 'Mixer (CV+NLP)',
            'color': '#e5be60',
            'y_limit': 18000,
        },
        {
            'name': 'cv_nlp_vit_small',
            'prefix': f'{base_path_cvnlp}/vit/lr1e-3_PassClassifier_false',
            'label': 'ViT (CV+NLP)',
            'color': '#6bb99f',
            'y_limit': 25000,
        },
    ]

    for config in cvnlp_configs:
        print(f"\n→ Plotting {config['label']}...")
        plot_scalar_alignment(
            data_prefix=config['prefix'],
            output_path=str(output_dir / f"{config['name']}.pdf"),
            arch_label=config['label'],
            color=config['color'],
            label_size=label_size,
            linewidth=linewidth,
            y_limit=config['y_limit'],
            show_outliers=True,
        )

    # DLN experiments (different depths)
    base_path_dln = '/home/pz/hellway/libcontinual/output/dln_corrected/whitened_1_rank10'

    for block_depth in [0, 1, 2, 3, 4]:
        from styles import block_depth_to_layer_depth
        layer_depth = block_depth_to_layer_depth(block_depth)
        wd = '1e-3' # 0.001 if block_depth < 4 else 0.0001

        print(f"\n→ Plotting DLN depth={layer_depth}...")
        plot_scalar_alignment(
            data_prefix=f'{base_path_dln}/base_lr1e-1_lr0.5_base_wd1e-3_wd{wd}_depth{block_depth}',
            output_path=str(output_dir2 / f"dln_{layer_depth}.pdf"),
            arch_label=f'DLN-{layer_depth}',
            color=purple,
            label_size=label_size,
            linewidth=linewidth,
            y_limit=15000,
            show_outliers=True,
        )


    # Combined plot: DLN L=2, 4, 6, 8 (Box plot with connecting lines)
    print("\n→ Plotting DLN combined box plot (L=2, 4, 6, 8)...")
    dln_combined_configs = []
    colors_for_depths = ["#f0a0a0", "#d95757", "#a6192e"]

    for idx, block_depth in enumerate([1, 2, 3]):
        from styles import block_depth_to_layer_depth
        layer_depth = block_depth_to_layer_depth(block_depth)
        wd = '1e-3' #0.001 if block_depth < 4 else 0.0001

        dln_combined_configs.append({
            'prefix': f'{base_path_dln}/base_lr1e-1_lr0.5_base_wd1e-3_wd{wd}_depth{block_depth}',
            'label': f'L={layer_depth}',
            'color': colors_for_depths[idx],
            'n_runs': 5,
        })

    plot_multiple_alignments_box(
        configs=dln_combined_configs,
        output_path=str(output_dir2 / "dln_combined_4_6_8.pdf"),
        label_size=label_size,
        linewidth=linewidth,
        figsize=(7, 5),  # Compact size
        y_limit=5000,  # Y-axis limit
        y_ticks=[0, 4000],
        x_ticks=[0, 40, 80],
        connect_medians=False,
        offset_boxes=False,
    )


    # Combined plot: CIFAR-100 architectures (ResNet18, ViT-Small, Mixer)
    print("\n→ Plotting CIFAR-100 architectures comparison...")
    cifar_configs = [
        {
            'prefix': f'{base_path}/resnet18/lr1e-3_PassClassifier_false',
            'label': 'ResNet-18',
            'color': '#619ac5',
            'n_runs': 5,
        },
        {
            'prefix': f'{base_path}/vit_small/lr1e-2_PassClassifier_false',
            'label': 'ViT-Small',
            'color': '#6bb99f',
            'n_runs': 5,
        },
        {
            'prefix': f'{base_path}/mixer/lr1e-2_PassClassifier_false',
            'label': 'MLP-Mixer',
            'color': '#e5be60',
            'n_runs': 5,
        },
    ]

    plot_multiple_alignments_box(
        configs=cifar_configs,
        output_path=str(output_dir / "cifar100_architectures.pdf"),
        label_size=label_size,
        linewidth=linewidth,
        figsize=(7, 5),
        y_limit=10000,
        y_ticks=[0, 10000],
        x_ticks=[0, 20, 40, 60],
        connect_medians=False,
    )

    # Combined plot: Cross-modal architectures (CV+NLP Mixer, CV+NLP ViT)
    print("\n→ Plotting cross-modal architectures comparison...")
    cvnlp_combined_configs = [
        {
            'prefix': f'{base_path_cvnlp}/vit/lr1e-2_PassClassifier_false',
            'label': 'ViT-Small',
            'color': '#6bb99f',
            'n_runs': 5,
        },
        {
            'prefix': f'{base_path_cvnlp}/mixer/lr1e-2_PassClassifier_false',
            'label': 'Mixer',
            'color': '#e5be60',
            'n_runs': 5,
        },
    ]

    plot_multiple_alignments_box(
        configs=cvnlp_combined_configs,
        output_path=str(output_dir / "cvnlp_architectures.pdf"),
        label_size=label_size,
        linewidth=linewidth,
        figsize=(7, 5),
        y_limit=300,  # Adjusted for much smaller alignment values
        y_ticks=[0, 150, 300],
        x_ticks=[0, 40, 80],
        connect_medians=False,
    )

    legend_handles = [
        Patch(facecolor='#619ac5', edgecolor='#619ac5', label='ResNet'),
        Patch(facecolor='#6bb99f', edgecolor='#6bb99f', label='ViT'),
        Patch(facecolor='#e5be60', edgecolor='#e5be60', label='Mixer'),
        Line2D([], [], color='none', label='DLN:'),
        Patch(facecolor='#f0a0a0', edgecolor='#f0a0a0', label='L=4'),
        Patch(facecolor='#d95757', edgecolor='#d95757', label='L=6'),
        Patch(facecolor='#a6192e', edgecolor='#a6192e', label='L=8'),
    ]
    fig, ax = plt.subplots(figsize=(12, 0.8))
    ax.axis('off')
    ax.legend(handles=legend_handles, loc='center', ncol=7, frameon=False,
              fontsize=22, handlelength=1.0, columnspacing=0.65, handletextpad=0.3)
    fig.savefig(output_dir2 / 'figure2_legend.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)

    print("\n" + "="*60)
    print("✅ All plots generated successfully!")
    print("="*60)


if __name__ == '__main__':
    main()
