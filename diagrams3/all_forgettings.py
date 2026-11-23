from comet_ml.query import Parameter

from forgettings import plot_approximated_forgettings, separate_legend
from styles import block_depth_to_layer_depth


def plot_cross_modal(root, figure_style):
    cross_modal_plots = [
        ('cv_nlp_vit_small', 'vit_small', False),
        ('cv_nlp_mixer', 'mixer', False),
    ]
    for name, backbone, pass_classifier in cross_modal_plots:
        plot_approximated_forgettings(
            project_name='cross-modal',
            backbone=backbone,
            lr=1e-3,
            pass_classifier=pass_classifier,
            output_path=root + name + '.pdf',
            y_tick_count=2,
            cross_modal=True,
            **figure_style,
        )


def main(cross_modal_only=False):
    root = 'outputs/main3/approximated_forgettings/'
    figure_style = {
        'label_size': 54,
        'tick_size': 48,
        'linewidth': 12,
        'legend': False,
        'allow_inconsistent_steps': True,
    }

    if cross_modal_only:
        plot_cross_modal(root, figure_style)
        return

    separate_legend(root + 'legend.pdf', label_size=48)

    cv_plots = [
        ('resnet18', 'resnet18', 1e-3, True, 0.1),
        ('vit_small', 'vit_small', 1e-2, False, 1.5),
        ('mixer', 'mixer', 1e-2, False, 0.5),
    ]
    for name, backbone, learning_rate, pass_classifier, y_limit in cv_plots:
        plot_approximated_forgettings(
            project_name='cv',
            backbone=backbone,
            lr=learning_rate,
            pass_classifier=pass_classifier,
            output_path=root + name + '.pdf',
            y_limit=y_limit,
            **figure_style,
        )

    plot_cross_modal(root, figure_style)

    dln_y_limits = {4: 0.2, 6: 0.1, 10: 0.4}
    for block_depth in [0, 1, 2, 3, 4]:
        layer_depth = block_depth_to_layer_depth(block_depth)
        rank_query = Parameter('tasks|mnist|rank')
        depth_query = Parameter('backbone|kwargs|depth')
        whitened_query = Parameter('tasks|mnist|whitened')
        plot_approximated_forgettings(
            project_name='phase-transition-corrected',
            output_path=root + f'dln_{layer_depth}.pdf',
            query=(
                (rank_query == 10)
                & (depth_query == block_depth)
                & (whitened_query == 'true')
            ),
            backbone=None,
            lr=None,
            pass_classifier=None,
            y_limit=dln_y_limits.get(layer_depth),
            **figure_style,
        )


if __name__ == '__main__':
    import sys

    main(cross_modal_only='--cross-modal-only' in sys.argv)
