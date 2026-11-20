import sys
sys.path.insert(0, '/data/zj/Nature/diagrams_my/diagrams')

from alignment import plot_alignment
from matplotlib import pyplot as plt
from PIL import Image
import os

def main():
    label_size = 24
    linewidth = 6

    models = [
        {
            'name': 'ResNet',
            'data_root': '/home/pz/hellway/libcontinual/output/cv/resnet18/lr1e-3_PassClassifier_false_1',
            'output': '/tmp/_cdf_resnet18.png',
            'compared_points': [0.03, 0.10],
            'x_limit_left': -0.5,
            'x_limit_right': 3.0,
        },
        {
            'name': 'ViT',
            'data_root': '/home/pz/hellway/libcontinual/output/cv/vit_small/lr1e-2_PassClassifier_false_1',
            'output': '/tmp/_cdf_vit_small.png',
            'compared_points': [0.03, 0.10],
            'x_limit_left': -2,
            'x_limit_right': 8.0,
        },
        {
            'name': 'MLP-Mixer',
            'data_root': '/home/pz/hellway/libcontinual/output/cv/mixer/lr1e-2_PassClassifier_false_1',
            'output': '/tmp/_cdf_mixer.png',
            'compared_points': [0.03, 0.10],
            'x_limit_left': -1.0,
            'x_limit_right': 3,
        },
    ]

    # Generate individual plots using diagrams/ style
    for m in models:
        plot_alignment(
            data_root=m['data_root'],
            output_path=m['output'],
            compared_points=m['compared_points'],
            has_x_label=False,
            has_y_label=False,
            label_size=label_size,
            linewidth=linewidth,
            x_limit_right=m['x_limit_right'],
            x_limit_left=m['x_limit_left'],
        )

    # Combine
    images = [Image.open(m['output']) for m in models]
    names = [m['name'] for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, img, name in zip(axes, images, names):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(name, fontsize=label_size, pad=10)

    fig.supxlabel('Eigenvalue', fontsize=label_size, y=-0.02)
    fig.supylabel('Projection CDF', fontsize=label_size, x=0.02)

    plt.tight_layout()
    out_dir = 'outputs/main/cdf'
    plt.savefig(f'{out_dir}/combined_resnet_vit_mlp.pdf', bbox_inches='tight')
    plt.savefig(f'{out_dir}/combined_resnet_vit_mlp.png', bbox_inches='tight', dpi=300)
    plt.close()

    # Cleanup
    for m in models:
        os.remove(m['output'])

    print('Saved.')


if __name__ == '__main__':
    main()
