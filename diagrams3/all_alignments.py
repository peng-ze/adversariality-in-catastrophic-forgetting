from alignment import plot_alignment, separate_legend
from styles import block_depth_to_layer_depth, blue, green, orange

def main():
    label_size = 52
    linewidth = 8

    for block_depth in [0,1, 2, 3, 4]:
        layer_depth = block_depth_to_layer_depth(block_depth)
        wd = '1e-3' # if block_depth < 4 else '1e-4'
        print(layer_depth)
        plot_alignment(
            data_root=f'/home/pz/hellway/libcontinual/output/dln_corrected/whitened_1_rank10/base_lr1e-1_lr0.5_base_wd1e-3_wd{wd}_depth{block_depth}_1',
            output_path=f'outputs/main3/cdf/dln_{layer_depth}.pdf',
            compared_points=[0.05, 0.20, 0.40],
            has_x_label=False,
            has_y_label=False,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=5,
            x_limit_left=-2,
            tick_size=52,
            element_fontsize=44
        )


    separate_legend('outputs/main3/cdf/legend.pdf')

    plot_alignment(
        data_root='/home/pz/hellway/libcontinual/output/cv/mixer/lr1e-2_PassClassifier_false_1',
        output_path='outputs/main3/cdf/mixer.pdf',
        actual_color='#e5be60',
        compared_points=[0.03, 0.10],
        has_x_label=False,
        has_y_label=False,
        label_size=label_size,
        linewidth=linewidth,
        x_limit_right=3,
        x_limit_left=-1.0,
    )

    plot_alignment(
        data_root='/home/pz/hellway/libcontinual/output/cv/vit_small/lr1e-2_PassClassifier_false_1',
        output_path='outputs/main3/cdf/vit_small.pdf',
        actual_color='#6bb99f',
        compared_points=[0.03, 0.10],
        has_x_label=True,
        has_y_label=False,
        label_size=label_size,
        linewidth=linewidth,
        x_limit_right=8.0,
        x_limit_left=-2,
    )

    plot_alignment(
        data_root='/home/pz/hellway/libcontinual/output/cv/resnet18/lr1e-3_PassClassifier_false_1',
        output_path='outputs/main3/cdf/resnet18.pdf',
        actual_color='#619ac5',
        compared_points=[0.03, 0.10],
        has_x_label=False,
        has_y_label=True,
        label_size=label_size,
        linewidth=linewidth,
        x_limit_right=3.0,
        x_limit_left=-0.5,
    )

    plot_alignment(
        data_root='/home/pz/hellway/libcontinual/output/cvnlp/mixer/lr1e-3_PassClassifier_false_1',
        output_path='outputs/main3/cdf/cv_nlp_mixer.pdf',
        actual_color='#e5be60',
        compared_points=[0.015, 0.05],
        has_x_label=False,
        has_y_label=False,
        label_size=label_size,
        linewidth=linewidth,
        x_limit_right=3,
        x_limit_left=-0.5,
    )

    plot_alignment(
        data_root='/home/pz/hellway/libcontinual/output/cvnlp/vit/lr1e-3_PassClassifier_false_1',
        output_path='outputs/main3/cdf/cv_nlp_vit_small.pdf',
        actual_color='#6bb99f',
        compared_points=[0.05, 0.10],
        has_x_label=False,
        has_y_label=False,
        label_size=label_size,
        linewidth=linewidth,
        x_limit_right=8,
        x_limit_left=-1.0,
    )

if __name__ == '__main__':
    main()
