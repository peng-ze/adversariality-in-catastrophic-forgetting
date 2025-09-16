from forgettings import plot_approximated_forgettings, separate_legend

def main():
    root = 'outputs/main/approximated_forgettings/'

    separate_legend(root + 'legend.pdf')
    return 

    plot_approximated_forgettings(
        project_name='cross-modal',
        backbone='mixer',
        lr=1e-3,
        pass_classifier=True,
        output_path=root + 'cv_nlp_mixer.pdf',
        legend=False,
    )
    
    plot_approximated_forgettings(
        project_name='cross-modal',
        backbone='vit_small',
        lr=1e-3,
        pass_classifier=False,
        output_path=root + 'cv_nlp_vit_small.pdf',
        legend=False
    )

    plot_approximated_forgettings(
        project_name='cv',
        backbone='resnet18',
        lr=1e-3,
        pass_classifier=True,
        output_path=root + 'resnet18.pdf',
        y_limit=0.10,
        y_limit_bottom=-0.005,
        legend=False,
    )

    plot_approximated_forgettings(
        project_name='cv',
        backbone='mixer',
        lr=1e-2,
        pass_classifier=False,
        output_path=root + 'mixer.pdf',
        legend=False,
    )
    
    plot_approximated_forgettings(
        project_name='cv',
        backbone='vit_small',
        lr=1e-2,
        pass_classifier=False,
        output_path=root + 'vit_small.pdf',
        legend=False
    )

if __name__ == '__main__':
    main()