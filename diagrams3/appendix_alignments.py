from alignment import plot_alignment, separate_legend
from styles import block_depth_to_layer_depth

def main():
    label_size = 24
    linewidth = 6

    for i in range(1, 5+1):
        for block_depth in [0,1, 2, 3, 4]:
            layer_depth = block_depth_to_layer_depth(block_depth)
            wd = '1e-3' # 0.001 if block_depth < 4 else 0.0001
            try:
                plot_alignment(
                    data_root=f'/home/pz/hellway/libcontinual/output/dln_corrected/whitened_1_rank10/base_lr1e-1_lr0.5_base_wd1e-3_wd{wd}_depth{block_depth}_{i}',
                    output_path=f'outputs/appendix2/cdf/dln_{layer_depth}_{i}.pdf',
                    compared_points=[0.25, 0.40] if not (layer_depth == 10 and (i == 4 or i == 2)) else [0.42],
                    has_x_label=False,
                    has_y_label=False,
                    label_size=label_size,
                    linewidth=linewidth,
                    x_limit_right=5,
                    x_limit_left=-2,
                )
            except: pass
        plot_alignment(
            data_root=f'/home/pz/hellway/libcontinual/output/cv/mixer/lr1e-2_PassClassifier_false_{i}',
            output_path=f'outputs/appendix2/cdf/mixer_{i}.pdf',
            compared_points=[0.03, 0.10],
            has_x_label=False,
            has_y_label=False,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=5,
            x_limit_left=-1.0
        )

        plot_alignment(
            data_root=f'/home/pz/hellway/libcontinual/output/cv/vit_small/lr1e-2_PassClassifier_false_{i}',
            output_path=f'outputs/appendix2/cdf/vit_small_{i}.pdf',
            compared_points=[0.03, 0.10],
            has_x_label=True,
            has_y_label=False,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=10.0,
            x_limit_left=-2
        )

        plot_alignment(
            data_root=f'/home/pz/hellway/libcontinual/output/cv/resnet18/lr1e-3_PassClassifier_false_{i}',
            output_path=f'outputs/appendix2/cdf/resnet18_{i}.pdf',
            compared_points=[0.03, 0.10],
            has_x_label=False,
            has_y_label=True,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=5.0,
            x_limit_left=-0.5
        )

        plot_alignment(
            data_root=f'/home/pz/hellway/libcontinual/output/cvnlp/mixer/lr1e-3_PassClassifier_false_{i}',
            output_path=f'outputs/appendix2/cdf/cv_nlp_mixer_{i}.pdf',
            compared_points=[0.05] if i < 5 else [],
            has_x_label=False,
            has_y_label=False,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=5,
            x_limit_left=-0.5
        )

        plot_alignment(
            data_root=f'/home/pz/hellway/libcontinual/output/cvnlp/vit/lr1e-3_PassClassifier_false_{i}',
            output_path=f'outputs/appendix2/cdf/cv_nlp_vit_small_{i}.pdf',
            compared_points=[0.05, 0.10],
            has_x_label=False,
            has_y_label=False,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=10,
            x_limit_left=-1.0
        )

if __name__ == '__main__':
    main()