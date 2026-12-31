"""Seed-level comparison of transition and no-transition rank slopes.

Uses only saved per-weight measurements; no resampling of rank points as if
they were independent experiments. Inference is conditional on the shared
task/probe random draws. Final claims should use the completed five-seed grid.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp


def holm(pvalues):
    """Holm step-down adjusted p-values, retaining the full test family."""
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def analyze(source, output, seeds, ranks):
    data = pd.read_csv(source / 'trainer_measurements.csv')
    data = data[data['mode'] == 'expected_new_task']
    if data.duplicated(['d', 'L', 'r', 'p', 'seed']).any():
        raise ValueError('Duplicate observations: select one protocol')
    if data.uniform_phi.nunique() != 1:
        raise ValueError('Do not mix target spectra')
    output.mkdir(parents=True, exist_ok=True)
    effects, tests = [], []
    for (d, p), group in data.groupby(['d', 'p']):
        boundary = group[group.L * 2 == p]
        scores, slopes, theoretical = [], [], []
        for seed in seeds:
            curve = boundary[(boundary.seed == seed) & boundary.r.isin(ranks)].sort_values('r')
            if set(curve.r) != set(ranks):
                continue
            if not np.isfinite(curve[['alignment', 'theory_alignment']]).all().all():
                raise ValueError('Nonfinite alignment')
            if (curve[['alignment', 'theory_alignment']] <= 0).any().any():
                raise ValueError('Nonpositive alignment')
            x = np.log(curve.r.to_numpy())
            measured = float(np.polyfit(x, np.log(curve.alignment), 1)[0])
            full_phase = float(np.polyfit(x, np.log(curve.theory_alignment), 1)[0])
            phase = 1 - p / 2
            no_phase = -p / 2
            # Positive score means the transition prediction is closer.
            score = (measured - no_phase)**2 - (measured - phase)**2
            slopes.append(measured)
            scores.append(score)
            theoretical.append(full_phase)
            effects.append(dict(d=int(d), p=int(p), L=int(p/2), seed=seed,
                measured_slope=measured, transition_full_slope=full_phase,
                transition_leading_slope=1-p/2, no_transition_slope=no_phase,
                transition_squared_error=(measured-phase)**2,
                no_transition_squared_error=(measured-no_phase)**2,
                improvement=score,
                full_theory_improvement=(measured-no_phase)**2-(measured-full_phase)**2))
        if theoretical and not np.allclose(theoretical, theoretical[0], rtol=1e-12, atol=1e-12):
            raise ValueError('Theoretical slopes differ across old seeds')
        row = dict(d=int(d), p=int(p), L=int(p/2), n=len(scores),
                   status='pending', requested_seeds=seeds)
        if scores:
            row.update(mean_slope=float(np.mean(slopes)),
                       full_theory_slope=theoretical[0], no_transition_slope=-p/2,
                       mean_improvement=float(np.mean(scores)))
        # Do not report two-seed significance or silently use a changing subset.
        if len(scores) == len(seeds) and len(scores) >= 3:
            result = ttest_1samp(scores, 0, alternative='greater')
            ci = ttest_1samp(scores, 0).confidence_interval(.95)
            slope_ci = ttest_1samp(slopes, 0).confidence_interval(.95)
            signs = np.array(list(itertools.product((-1, 1), repeat=len(scores))))
            null = (signs * np.asarray(scores)).mean(axis=1)
            exact = float(np.mean(null >= np.mean(scores) - 1e-14))
            row.update(status='exploratory' if len(seeds) < 5 else 'five_seed_analysis',
                       t_statistic=float(result.statistic), p_t_one_sided=float(result.pvalue),
                       improvement_ci95_low=float(ci.low), improvement_ci95_high=float(ci.high),
                       slope_ci95_low=float(slope_ci.low), slope_ci95_high=float(slope_ci.high),
                       p_exact_sign_flip=exact)
        tests.append(row)
    # The family includes every requested order/width even if some are pending.
    # Pending tests get p=1, so incomplete coverage cannot reduce the correction.
    for raw, corrected in [('p_t_one_sided', 'p_t_holm'), ('p_exact_sign_flip', 'p_exact_holm')]:
        adjusted = holm([r.get(raw, 1.) for r in tests])
        for row, value in zip(tests, adjusted):
            if raw in row:
                row[corrected] = float(value)
    pd.DataFrame(effects).to_csv(output / 'per_seed_slope_comparison.csv', index=False)
    pd.DataFrame(tests).to_csv(output / 'transition_tests.csv', index=False)
    notes = {
        'hypothesis': 'Mean [(b + p/2)^2 - (b - (1-p/2))^2] > 0 at L=p/2.',
        'unit': 'One independently trained old-weight seed; five ranks estimate its slope.',
        'conditional_inference': 'All models reuse task/probe draws. Tests describe old-training-seed '
             'variation conditional on those draws, not uncertainty over independent Monte Carlo ensembles.',
        'parametric_assumption': 'The t test assumes independent, approximately normal seed-level '
             'improvements. Three/five seeds cannot establish normality. Report effect/CI and exact sensitivity.',
        'exact_assumption': 'Sign-flip sensitivity assumes independent symmetric seed-level improvements '
             'under the null. With n seeds its minimum one-sided p is 2^-n; power is limited.',
        'multiplicity': 'Holm across all order/width rows, with pending rows assigned p=1. '
             'CIs are pointwise 95%, not simultaneous. Do not stop training based on interim significance.',
        'comparison': 'Primary transition prediction is 1-p/2 versus no-transition -p/2. '
             'The full-theory finite-r slope and its improvement are saved separately as diagnostics.',
        'sources': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html',
                    'https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html'],
        'results': tests,
    }
    (output / 'transition_tests.json').write_text(json.dumps(notes, indent=2) + '\n')
    print(pd.DataFrame(tests).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument('--ranks', nargs='+', type=int, default=[2, 4, 6, 8, 10])
    args = parser.parse_args()
    analyze(args.source, args.output or args.source / 'transition_statistics', args.seeds, args.ranks)
