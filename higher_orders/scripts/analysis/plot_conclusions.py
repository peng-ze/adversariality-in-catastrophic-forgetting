"""Plot uncalibrated accuracy, rank exponents, and depth dependence from saved CSV.

Example: python scripts/analysis/plot_conclusions.py RESULTS --seeds 1 2 3
Incomplete rank/seed curves are omitted and listed in the coverage report.
This postprocessing script never imports training code or accesses a GPU.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def save(fig, output, name):
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def label_slope(ax, ranks, values, text, color, below=False, neighbors=()):
    """Place text parallel to a line with a perpendicular gap in screen points."""
    ranks, values = np.asarray(ranks), np.asarray(values)
    i = max(0, len(ranks) - 3)
    x = np.sqrt(ranks[i] * ranks[i + 1])
    y = np.sqrt(values[i] * values[i + 1])
    a, b = ax.transData.transform([(ranks[i], values[i]), (ranks[i+1], values[i+1])])
    angle = np.arctan2(*(b-a)[::-1])
    side = -1 if below else 1
    normal = side * np.array([-np.sin(angle), np.cos(angle)])
    anchor = ax.transData.transform((x, y))
    gaps = []
    for other_ranks, other_values, *_ in neighbors:
        other_y = np.exp(np.interp(np.log(x), np.log(other_ranks), np.log(other_values)))
        gap = np.dot(ax.transData.transform((x, other_y)) - anchor, normal) * 72 / ax.figure.dpi
        if gap > 1:  # Exclude the current curve and curves on the opposite side.
            gaps.append(gap)
    available = min(gaps, default=40)
    label = ax.annotate(text, (x, y), xytext=(0, 0), textcoords='offset points',
                        rotation_mode='anchor', ha='center',
                        va='top' if below else 'bottom', fontsize=8, color=color)
    # Mathtext accents make the actual text taller than its nominal font size.
    # Measure it before rotating, then reserve a gap on both sides of the text.
    renderer = ax.figure.canvas.get_renderer()
    for fontsize in np.arange(8, 4.99, -.25):
        label.set_fontsize(fontsize)
        height = label.get_window_extent(renderer).height * 72 / ax.figure.dpi
        if height + 3 <= available:
            break
    distance = min(10, max(1, (available - height) / 2))
    label.set_position(distance * normal)
    label.set_rotation(np.degrees(angle))


def plot(source, output, seeds, ranks):
    frame = pd.read_csv(source / 'trainer_measurements.csv')
    frame = frame[frame['mode'] == 'expected_new_task'].copy()
    if frame.empty:
        raise ValueError('No expected-new-task measurements')
    keys = ['d', 'L', 'r', 'p', 'seed']
    if frame.duplicated(keys).any() or frame.uniform_phi.nunique() != 1:
        raise ValueError('Select a single experiment protocol and task-seed series')
    if not np.isfinite(frame[['alignment', 'theory_alignment']]).all().all():
        raise ValueError('Nonfinite alignment')
    if (frame[['alignment', 'theory_alignment']] <= 0).any().any():
        raise ValueError('Log plots require positive alignments')
    if (frame.p > 2 * frame.L).any():
        raise ValueError('Derivative order exceeds polynomial degree')
    if (frame.groupby(['d', 'L', 'r', 'p']).theory_alignment.nunique() > 1).any():
        raise ValueError('Normalized theory must be identical across old seeds')
    curve_frame = frame.copy()
    history = source / 'all_historical_measurements.csv'
    if history.exists():
        frame = pd.read_csv(history)
        frame = frame[frame['mode'] == 'expected_new_task'].copy()
        if (not np.isfinite(frame[['alignment', 'theory_alignment']]).all().all()
                or (frame[['alignment', 'theory_alignment']] <= 0).any().any()):
            raise ValueError('Invalid historical control observations')
    if 'selected_for_grid' not in frame:
        frame['selected_for_grid'] = True
    accuracy_count = len(frame)
    control_count = int((~frame.selected_for_grid).sum())
    selection_path = source / 'protocol_selection.json'
    policy = json.loads(selection_path.read_text())['policy'] if selection_path.exists() else ''
    training_note = '\nTraining: ' + policy if policy and policy != 'All supplied runs' else ''
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 10})
    norm = Normalize(vmin=2, vmax=20)
    cmap = plt.cm.viridis
    depth_map = ScalarMappable(norm=norm, cmap=cmap)
    frame['ratio'] = frame.alignment / frame.theory_alignment
    frame['estimate_over_measured'] = frame.theory_alignment / frame.alignment
    ratio_columns = ['d', 'L', 'r', 'p', 'seed', 'alignment', 'theory_alignment',
                     'ratio', 'estimate_over_measured', 'selected_for_grid', 'source']
    frame[ratio_columns].to_csv(output / 'accuracy_per_weight.csv', index=False)
    def extrema(group):
        low = group.loc[group.estimate_over_measured.idxmin()]
        high = group.loc[group.estimate_over_measured.idxmax()]
        def point(row):
            return {**{key:int(row[key]) for key in ['d', 'L', 'r', 'p', 'seed']},
                    'estimate_over_measured':float(row.estimate_over_measured),
                    'source':str(row.source), 'selected_for_grid':bool(row.selected_for_grid)}
        return dict(minimum=point(low), maximum=point(high), points=len(group))
    (output / 'tightness_extrema.json').write_text(json.dumps(dict(
        ratio_definition='full theoretical estimate / measured alignment; each old weight separately',
        global_extrema=extrema(frame),
        selected_grid_extrema=extrema(frame[frame.selected_for_grid]),
        by_order=[dict(p=int(p), **extrema(g)) for p, g in frame.groupby('p')],
        by_configuration=[dict(d=int(d), L=int(L), p=int(p), **extrema(g))
                          for (d, L, p), g in frame.groupby(['d', 'L', 'p'])]), indent=2) + '\n')

    # All old weights remain separate: neither a fitted coefficient nor pooling
    # the numerator/reference/norm moments can change the accuracy scatter.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    accuracy = []
    control_label_added = False
    for p, group in frame.groupby('p'):
        for (boundary, control), subset in group.groupby([group.L == p / 2, ~group.selected_for_grid]):
            marker = 'X' if control else ('D' if boundary else 'o')
            label = 'Prior-protocol control' if control and not control_label_added else None
            control_label_added |= bool(control)
            axes[0].scatter(subset.theory_alignment, subset.alignment,
                            s=22, alpha=.65, c=subset.L, norm=norm, cmap=cmap, marker=marker,
                            edgecolors='black' if boundary or control else 'none', linewidths=.5, label=label)
            axes[1].scatter(subset.theory_alignment, subset.ratio,
                            s=22, alpha=.65, c=subset.L, norm=norm, cmap=cmap, marker=marker,
                            edgecolors='black' if boundary or control else 'none', linewidths=.5)
        error = (group.ratio - 1).abs()
        accuracy.append(dict(p=int(p), points=len(group), max_relative_error=float(error.max()),
                             median_relative_error=float(error.median()),
                             p95_relative_error=float(error.quantile(.95)),
                             min_estimate_over_measured=float(group.estimate_over_measured.min()),
                             max_estimate_over_measured=float(group.estimate_over_measured.max())))
    lo = min(frame.alignment.min(), frame.theory_alignment.min()) * .8
    hi = max(frame.alignment.max(), frame.theory_alignment.max()) * 1.25
    axes[0].plot([lo, hi], [lo, hi], 'k--', lw=1, label='Measured = predicted')
    axes[0].set(xscale='log', yscale='log', xlabel='Full theoretical estimate', ylabel='Measured alignment')
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].axhline(1, color='black', ls='--', lw=1)
    axes[1].set(xscale='log', xlabel='Full theoretical estimate', ylabel='Measured / predicted')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.colorbar(depth_map, ax=axes, label='Depth L', ticks=[2, 4, 8, 12, 16, 20])
    fig.suptitle(f'All {len(frame)} per-weight observations, including {control_count} prior-protocol controls; '
                 'no fitted scale; diamonds: L=p/2')
    save(fig, output, 'accuracy_all_points')
    pd.DataFrame(accuracy).to_csv(output / 'accuracy_by_order.csv', index=False)

    frame = curve_frame  # Rank/depth curves never average different decay protocols.
    summaries, skipped, depth_checks, point_records = [], [], [], []
    for (d, p), group in frame.groupby(['d', 'p']):
        curves = []
        for L, part in group.groupby('L'):
            chosen = part[part.seed.isin(seeds) & part.r.isin(ranks)]
            expected = {(r, seed) for r in ranks for seed in seeds}
            found = set(zip(chosen.r, chosen.seed))
            if found != expected:
                skipped.append(dict(d=int(d), p=int(p), L=int(L),
                                    missing=[list(x) for x in sorted(expected - found)]))
                continue
            mean = chosen.groupby('r').agg(measured=('alignment', 'mean'),
                    seed_sd=('alignment', 'std'), theory=('theory_alignment', 'first'))
            mean = mean.sort_index()
            m, t = slope(mean.index, mean.measured), slope(mean.index, mean.theory)
            exponent = 1 - p / 2 if 2 * L == p else -p / 2
            summaries.append(dict(d=int(d), p=int(p), L=int(L), seeds=seeds,
                                  measured_slope=m, full_theory_slope=t,
                                  leading_exponent=exponent))
            curves.append((L, mean, m, t))
            for r, row in mean.iterrows():
                point_records.append(dict(d=int(d), p=int(p), L=int(L), r=int(r),
                                          old_seed_count=len(seeds), **row.to_dict()))
        if not curves:
            continue
        fig = plt.figure(figsize=(15, 10 if p <= 4 else 8), layout='constrained')
        grid = fig.add_gridspec(2, 2, width_ratios=(1.6, 1))
        ax = fig.add_subplot(grid[:, 0])
        exp_ax = fig.add_subplot(grid[0, 1])
        dep_ax = fig.add_subplot(grid[1, 1])
        slope_labels = []
        y_bounds = []
        for L, mean, m, t in curves:
            color = cmap(norm(L))
            boundary = 2 * L == p
            y_bounds.extend(mean.theory.to_numpy())
            y_bounds.extend((mean.measured - mean.seed_sd.fillna(0)).to_numpy())
            y_bounds.extend((mean.measured + mean.seed_sd.fillna(0)).to_numpy())
            label = f'L={L}' + (' [transition]' if boundary else '')
            ax.loglog(mean.index, mean.measured, 'D-' if boundary else 'o-',
                      color=color, lw=2.3 if boundary else 1.3, ms=6 if boundary else 4,
                      markeredgecolor='black' if boundary else color, label=label)
            ax.loglog(mean.index, mean.theory, '--', color=color, lw=1, alpha=.8)
            exponent = 1 - p / 2 if boundary else -p / 2
            slope_labels.append((mean.index, mean.measured,
                                 rf'$\hat\beta={m:.3f}\approx {exponent:g}$', color, False))
            if boundary:
                # Shape-only counterfactual: retain the boundary amplitude at
                # the smallest rank, but remove the +1 change in the exponent.
                r0 = float(mean.index[0])
                guide = mean.theory.iloc[0] * (mean.index.to_numpy() / r0) ** (-p / 2)
                y_bounds.extend(guide)
                ax.loglog(mean.index, guide, ':', color=color, lw=2.2,
                          label=rf'No-transition guide: $\beta_0={-p/2:g}$ (anchor r={r0:g})')
                slope_labels.append((mean.index, guide,
                                     rf'No transition: $\beta_0={-p/2:g}$', color, True))
                ax.fill_between(mean.index, guide, mean.theory, color=color, alpha=.07)
            if len(seeds) > 1:
                # SD describes variation over old weights, not independent MC SE.
                ax.errorbar(mean.index, mean.measured, yerr=mean.seed_sd,
                            fmt='none', color=color, capsize=2)
            exp_ax.scatter(L, m, color=color, marker='D' if boundary else 'o',
                           edgecolors='black' if boundary else color, s=55 if boundary else 35)
            exp_ax.scatter(L, t, color=color, marker='x', s=40)
        exp_ax.axhline(-p / 2, color='gray', ls=':', label=f'L>p/2: leading exponent = {-p/2:g}')
        boundary_present = any(2 * L == p for L, *_ in curves)
        if boundary_present:
            exp_ax.scatter(p/2, 1-p/2, marker='*', color='black', s=90,
                           label=f'L=p/2: leading exponent = {1-p/2:g}')
        exp_ax.set(xlabel='Depth L', ylabel='Log-log slope with respect to r',
                   title='Markers: measured; crosses: full theory')
        exp_ax.legend(fontsize=8)
        for r in ranks:
            depths = np.array([L for L, *_ in curves])
            values = np.array([mean.loc[r, 'measured'] for _, mean, *_ in curves])
            theory = np.array([mean.loc[r, 'theory'] for _, mean, *_ in curves])
            dep_ax.semilogy(depths, values, '-', color='.5', lw=.8)
            dep_ax.semilogy(depths, theory, '--', color='.5', lw=.7)
            dep_ax.scatter(depths, values, c=depths, cmap=cmap, norm=norm, s=20)
            dep_ax.annotate(f'r={r}', (depths[-1], values[-1]), xytext=(5, 0),
                            textcoords='offset points', fontsize=8)
            for i in range(1, len(depths)):
                depth_checks.append(dict(d=int(d), p=int(p), r=r,
                    L_from=int(depths[i-1]), L_to=int(depths[i]),
                    measured_increase=bool(values[i] > values[i-1]),
                    theory_increase=bool(theory[i] > theory[i-1]),
                    measured_ratio=float(values[i]/values[i-1])))
        dep_ax.set(xlabel='Depth L', ylabel='Alignment', title='Depth effect at fixed r (no rescaling)')
        dep_ax.margins(x=.16)
        ax.set(xlabel='Rank r', ylabel='Alignment', title='Solid: measured mean; dashed: full theory')
        ax.set_xticks(ranks, labels=[str(r) for r in ranks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        # Error-bar cap artists can expand log autoscaling toward the origin.
        # Set the visible data range from the actual positive curves and SDs.
        positive_bounds = [value for value in y_bounds if value > 0]
        ax.set_xlim(min(ranks) / 1.08, max(ranks) * 1.08)
        ax.set_ylim(min(positive_bounds) / 2, max(positive_bounds) * 2)
        ax.legend(loc='upper left', bbox_to_anchor=(0, -.12), ncol=2, fontsize=8)
        for panel in (ax, exp_ax, dep_ax):
            panel.grid(alpha=.2)
        detail = '; error bars: SD across old weights' if len(seeds) > 1 else '; single-seed interim result'
        note = '' if boundary_present else '; L=p/2 not covered'
        fig.suptitle(f'p={p}, d={d}; old seeds {seeds}{detail}{note}\n'
                     r'$\hat\beta$: fitted log-log slope; $\beta_0$: no-transition exponent; '
                     'integer labels: leading theory; dashed curves retain corrections' + training_note)
        fig.colorbar(depth_map, ax=[exp_ax, dep_ax], label='Depth L', ticks=[2, 4, 8, 12, 16, 20], fraction=.05)
        fig.canvas.draw()  # Resolve panel geometry before measuring screen angles.
        for label in slope_labels:
            label_slope(ax, *label, neighbors=slope_labels)
        save(fig, output, f'rank_depth_p{p}_d{d}')
    pd.DataFrame(summaries).to_csv(output / 'rank_slopes.csv', index=False)
    pd.DataFrame(point_records).to_csv(output / 'plotted_seed_means.csv', index=False)
    pd.DataFrame(depth_checks).to_csv(output / 'depth_checks.csv', index=False)
    report = dict(curve_seeds=seeds, ranks=ranks, all_point_count=accuracy_count,
                  selected_grid_point_count=len(frame), prior_protocol_control_count=control_count,
                  completed_curves=len(summaries), omitted_incomplete_curves=skipped,
                  depth_nonincrease=[x for x in depth_checks if not x['measured_increase']],
                  note='Scatter retains historical protocol controls; curves use the declared training policy and the same requested seeds '
                       'and all ranks. p>2L has zero derivative and undefined normalized alignment; '
                       'it is not plotted as zero. Leading exponents are distinct from finite-range '
                       'full-theory slopes. No amplitude calibration of estimates. The no-transition '
                       'guide is a shape-only comparison anchored to boundary theory at minimum rank. '
                       'Coverage above describes the available data; incomplete rank/seed curves are omitted. '
                       'Completion of the full requested grid is established by its separate audit.')
    (output / 'coverage.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:report[k] for k in ['all_point_count', 'completed_curves', 'depth_nonincrease']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--ranks', type=int, nargs='+', default=[2, 4, 6, 8, 10])
    args = parser.parse_args()
    plot(args.source, args.output or args.source / 'conclusion_figures', args.seeds, args.ranks)
