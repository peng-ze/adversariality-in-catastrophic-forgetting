from forgettings import plot_approximated_forgettings, separate_legend
from styles import block_depth_to_layer_depth
from comet_ml.query import Parameter

def main():
    root = 'outputs/main2/approximated_forgettings/'

    # plot_approximated_forgettings(
        # project_name='cross-modal',
        # backbone='mixer',
        # lr=1e-3,
        # pass_classifier=False,
        # output_path=root + 'cv_nlp_mixer.pdf',
        # legend=False,
    # )

    separate_legend(root + 'legend.pdf')
    for block_depth in [0, 1, 2, 3, 4]:
        layer_depth = block_depth_to_layer_depth(block_depth)
        rank_query = Parameter('tasks|mnist|rank')
        depth_query = Parameter('backbone|kwargs|depth')
        whitened_query = Parameter('tasks|mnist|whitened')

        print(layer_depth)

        plot_approximated_forgettings(
            project_name='phase-transition-corrected',
            output_path=root + f'dln_{layer_depth}.pdf',
            legend=False,
            query=(
                (rank_query == 10) & (depth_query == block_depth) & (whitened_query == 'true')
            ),
            allow_inconsistent_steps=True,
            backbone=None, lr=None, pass_classifier=None, # overridden by query
        )

    # plot_approximated_forgettings(
        # project_name='cross-modal',
        # backbone='mixer',
        # lr=1e-3,
        # pass_classifier=True,
        # output_path=root + 'cv_nlp_mixer.pdf',
        # legend=False,
    # )
    
    # plot_approximated_forgettings(
        # project_name='cross-modal',
        # backbone='vit_small',
        # lr=1e-3,
        # pass_classifier=False,
        # output_path=root + 'cv_nlp_vit_small.pdf',
        # legend=False
    # )

    # plot_approximated_forgettings(
        # project_name='cv',
        # backbone='resnet18',
        # lr=1e-3,
        # pass_classifier=True,
        # output_path=root + 'resnet18.pdf',
        # y_limit=0.10,
        # y_limit_bottom=-0.005,
        # legend=False,
    # )

    # plot_approximated_forgettings(
        # project_name='cv',
        # backbone='mixer',
        # lr=1e-2,
        # pass_classifier=False,
        # output_path=root + 'mixer.pdf',
        # legend=False,
    # )
    
    # plot_approximated_forgettings(
        # project_name='cv',
        # backbone='vit_small',
        # lr=1e-2,
        # pass_classifier=False,
        # output_path=root + 'vit_small.pdf',
        # legend=False
    # )

if __name__ == '__main__':
    main()